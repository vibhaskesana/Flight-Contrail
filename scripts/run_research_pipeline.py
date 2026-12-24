"""
scripts/run_research_pipeline.py
================================
End-to-end reproducible research pipeline for IndiaContrail:
  Stage 1: Live OpenSky trajectory collection & cleaning (all 3 corridors)
  Stage 2: Live Open-Meteo (350-150 hPa) grid pull & spatiotemporal flight matching
  Stage 3: Weather validation — Open-Meteo vs ERA5 (2026-08-01) & GFS (2026-01-15)
  Stage 4: 4D NWP CoCiP simulations (Live Open-Meteo FL290-FL430 + ERA5 + GFS)
  Stage 5: Flight-grouped (zero-leakage) ML surrogate training & evaluation
  Stage 6: Diagnostic validation figures (300 DPI)
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from pycontrails import MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from pycontrails.physics import geo

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CORRIDORS, DATA_DIR
from data.openmeteo_client import (
    fetch_openmeteo_for_corridor,
    openmeteo_grid_to_cocip_met_and_rad,
)
from data.opensky_client import collect_and_save_corridor_trajectories
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.data_matching import match_flights_to_weather_grid
from physics.route_advisor import _inject_cocip_aircraft_vars
from physics.thermo import classify_contrail_condition, specific_humidity_to_rhi_pct

EXP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
FIG_DIR = os.path.join(EXP_DIR, "figures")
os.makedirs(EXP_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


# ── Helpers for cached ERA5 / GFS ───────────────────────────────────────────
def load_cached_era5_xr() -> xr.Dataset:
    path = os.path.join(DATA_DIR, "local_dataera5_Delhi-Mumbai_2026-01-15.nc.grib")
    ds = xr.open_dataset(path, engine="cfgrib")
    rename_map = {
        "isobaricInhPa": "level",
        "t": "air_temperature",
        "q": "specific_humidity",
        "u": "eastward_wind",
        "v": "northward_wind",
        "w": "lagrangian_tendency_of_air_pressure",
        "z": "geopotential",
        "ciwc": "specific_cloud_ice_water_content",
    }
    ds = (
        ds.drop_vars([c for c in ["valid_time", "number", "step"] if c in ds], errors="ignore")
        .rename(rename_map)
        .sortby(["level", "latitude", "longitude", "time"])
    )
    p_b = ds["level"].broadcast_like(ds["air_temperature"])
    rhi = specific_humidity_to_rhi_pct(ds["specific_humidity"].values, ds["air_temperature"].values, p_b.values)
    ds = ds.assign(rhi_pct=(ds["air_temperature"].dims, rhi.astype(np.float32)))
    return ds


def load_cached_gfs_xr() -> xr.Dataset:
    path = os.path.join(DATA_DIR, "gfs_Delhi-Mumbai_2026-01-15_00z_f012.nc")
    gfs = xr.open_dataset(path)
    t0 = pd.Timestamp(gfs.valid_time.values)
    ds0 = gfs[["t", "q", "u", "v", "w", "gh", "icmr"]].copy()
    ds0["z"] = ds0["gh"] * 9.80665
    ds0 = ds0.drop_vars(["gh", "time", "step", "valid_time", "gribfile_projection"], errors="ignore")
    ds_list = [ds0.expand_dims(time=[t0 + pd.Timedelta(hours=h)]) for h in [0, 6]]
    ds = (
        xr.concat(ds_list, dim="time")
        .rename(
            {
                "isobaricInhPa": "level",
                "t": "air_temperature",
                "q": "specific_humidity",
                "u": "eastward_wind",
                "v": "northward_wind",
                "w": "lagrangian_tendency_of_air_pressure",
                "z": "geopotential",
                "icmr": "ice_water_mixing_ratio",
            }
        )
        .sortby(["level", "latitude", "longitude", "time"])
    )
    p_b = ds["level"].broadcast_like(ds["air_temperature"])
    rhi = specific_humidity_to_rhi_pct(ds["specific_humidity"].values, ds["air_temperature"].values, p_b.values)
    ds = ds.assign(rhi_pct=(ds["air_temperature"].dims, rhi.astype(np.float32)))
    return ds


def build_rad_for_ds(ds: xr.Dataset, albedo: float = 0.30, olr_w_m2: float = 240.0) -> MetDataset:
    lons = ds["longitude"].values.astype(np.float32)
    lats = ds["latitude"].values.astype(np.float32)
    times = pd.to_datetime(ds["time"].values)
    # Expand time hourly across [t_min, t_max + 6h] so CoCiP advection stays covered
    t_full = pd.date_range(times.min(), times.max() + pd.Timedelta(hours=6), freq="1h")
    LO, LA, TI = np.meshgrid(lons, lats, np.arange(len(t_full)), indexing="ij")
    time_grid = t_full.to_numpy()[TI]
    sdr = geo.solar_direct_radiation(LO, LA, time_grid)
    tsr = ((1.0 - albedo) * sdr * 3600.0).astype(np.float32)
    ttr = np.full(LO.shape, -olr_w_m2 * 3600.0, dtype=np.float32)

    coords = {"longitude": lons, "latitude": lats, "time": t_full}
    dims = ["longitude", "latitude", "time"]
    ds_rad = xr.Dataset(
        {
            "top_net_solar_radiation": xr.DataArray(tsr, coords=coords, dims=dims, attrs={"units": "J m**-2"}),
            "top_net_thermal_radiation": xr.DataArray(ttr, coords=coords, dims=dims, attrs={"units": "J m**-2"}),
        }
    ).expand_dims({"level": [-1]})
    ds_rad.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    rad = MetDataset(ds_rad)
    rad.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    return rad


# ── Stage 1 & 2: Live Flights + Live Open-Meteo Matching ────────────────────
def run_live_collection_and_matching() -> tuple[pd.DataFrame, dict[str, xr.Dataset]]:
    print("\n=== STAGE 1 & 2: Live OpenSky + Live Open-Meteo (350-150 hPa) ===")
    flights = collect_and_save_corridor_trajectories()
    print(f"Collected {len(flights)} cleaned live aircraft across corridors.")

    om_grids: dict[str, xr.Dataset] = {}
    matched_frames = []
    for idx_c, c in enumerate(CORRIDORS):
        if idx_c > 0:
            time.sleep(2.0)
        tag = f"live_{c.name.replace(' ', '_')}_{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M')}"
        ds_om = fetch_openmeteo_for_corridor(c, nx=4, ny=4, forecast_days=2, save_raw_tag=tag)
        om_grids[c.name] = ds_om
        sub = flights[flights["corridor"] == c.name] if not flights.empty else pd.DataFrame()
        if not sub.empty:
            m = match_flights_to_weather_grid(sub, ds_om)
            matched_frames.append(m)

    if matched_frames:
        matched_all = pd.concat(matched_frames, ignore_index=True)
        # Estimate snapshot CO2 via OpenAP (assuming A320 typical narrow-body baseline)
        co2_vals = []
        for idx, row in matched_all.iterrows():
            try:
                fl_df = pd.DataFrame(
                    {
                        "longitude": [row["longitude"]],
                        "latitude": [row["latitude"]],
                        "altitude_ft": [row["altitude_ft"]],
                        "time": [row["time"]],
                    }
                )
                fl = build_flight_from_trajectory(fl_df, str(row.get("callsign") or f"FLT-{idx}"), "A320")
                fl = estimate_fuel_and_co2(fl, "A320")
                co2_vals.append(round(float(fl["co2_kg"].sum()), 1))
            except Exception:
                co2_vals.append(np.nan)
        matched_all["est_1_5h_co2_kg"] = co2_vals
    else:
        matched_all = pd.DataFrame()

    out_path = os.path.join(EXP_DIR, "live_matched_flights.csv")
    matched_all.to_csv(out_path, index=False)
    print(f"Saved {len(matched_all)} matched live flights to {out_path}")
    if not matched_all.empty:
        in_dom = matched_all[matched_all["in_weather_domain"] == True]
        above_40k = in_dom[in_dom["altitude_ft"] >= 40000.0]
        print(
            f"  In-domain flights: {len(in_dom)} | >=40,000 ft: {len(above_40k)} | "
            f"SAC+: {int(in_dom['sac_satisfied'].sum())} | ISSR: {int(in_dom['issr_satisfied'].sum())} | "
            f"Persistent: {int(in_dom['persistent_contrail'].sum())}"
        )
    return matched_all, om_grids


# ── Stage 3: Weather Validation (Open-Meteo vs ERA5 & GFS) ──────────────────
def run_weather_validation() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== STAGE 3: Weather Validation (Open-Meteo vs ERA5 & GFS) ===")
    del_bom = CORRIDORS[0]
    era5 = load_cached_era5_xr()
    gfs = load_cached_gfs_xr()

    # 3a. Open-Meteo historical forecast vs ERA5 on 2026-08-01 (levels 300,250,225,200,175)
    om_aug = fetch_openmeteo_for_corridor(
        del_bom,
        pressure_levels=[300, 250, 225, 200, 175],
        nx=4,
        ny=4,
        start_date="2026-08-01",
        end_date="2026-08-01",
        save_raw_tag="hist_20260801_del_bom",
    )
    era_times = pd.to_datetime(era5["time"].values)
    era_interp = era5.interp(
        level=om_aug["level"].values,
        latitude=om_aug["latitude"].values,
        longitude=om_aug["longitude"].values,
        time=era_times,
        method="linear",
    )
    om_aug_sub = om_aug.sel(time=era_times)

    detail_rows = []
    for p in om_aug_sub["level"].values:
        for t in era_times:
            t_era = era_interp["air_temperature"].sel(level=p, time=t).values.ravel()
            t_om = om_aug_sub["air_temperature"].sel(level=p, time=t).values.ravel()
            rhi_era = era_interp["rhi_pct"].sel(level=p, time=t).values.ravel()
            rhi_om = om_aug_sub["rhi_pct"].sel(level=p, time=t).values.ravel()
            for i in range(len(t_era)):
                if np.isfinite(t_era[i]) and np.isfinite(t_om[i]) and np.isfinite(rhi_era[i]) and np.isfinite(rhi_om[i]):
                    c_era = classify_contrail_condition(float(t_era[i]), float(rhi_era[i]), float(p))
                    c_om = classify_contrail_condition(float(t_om[i]), float(rhi_om[i]), float(p))
                    detail_rows.append(
                        {
                            "comparison": "OpenMeteo_vs_ERA5_2026-08-01",
                            "level_hPa": int(p),
                            "time": str(pd.Timestamp(t)),
                            "ref_T_K": float(t_era[i]),
                            "test_T_K": float(t_om[i]),
                            "ref_RHi_pct": float(rhi_era[i]),
                            "test_RHi_pct": float(rhi_om[i]),
                            "ref_issr": int(c_era["issr_satisfied"]),
                            "test_issr": int(c_om["issr_satisfied"]),
                            "ref_sac": int(c_era["sac_satisfied"]),
                            "test_sac": int(c_om["sac_satisfied"]),
                        }
                    )

    # 3b. Open-Meteo historical forecast vs GFS on 2026-01-15 12Z (levels 300,250,200)
    om_jan = fetch_openmeteo_for_corridor(
        del_bom,
        pressure_levels=[300, 250, 200],
        nx=4,
        ny=4,
        start_date="2026-01-15",
        end_date="2026-01-15",
        save_raw_tag="hist_20260115_del_bom",
    )
    t_gfs = pd.Timestamp("2026-01-15 12:00:00")
    gfs_interp = gfs.interp(
        level=om_jan["level"].values,
        latitude=om_jan["latitude"].values,
        longitude=om_jan["longitude"].values,
        time=t_gfs,
        method="linear",
    )
    om_jan_sub = om_jan.sel(time=t_gfs)
    for p in om_jan_sub["level"].values:
        t_ref = gfs_interp["air_temperature"].sel(level=p).values.ravel()
        t_test = om_jan_sub["air_temperature"].sel(level=p).values.ravel()
        rhi_ref = gfs_interp["rhi_pct"].sel(level=p).values.ravel()
        rhi_test = om_jan_sub["rhi_pct"].sel(level=p).values.ravel()
        for i in range(len(t_ref)):
            if np.isfinite(t_ref[i]) and np.isfinite(t_test[i]) and np.isfinite(rhi_ref[i]) and np.isfinite(rhi_test[i]):
                c_ref = classify_contrail_condition(float(t_ref[i]), float(rhi_ref[i]), float(p))
                c_test = classify_contrail_condition(float(t_test[i]), float(rhi_test[i]), float(p))
                detail_rows.append(
                    {
                        "comparison": "OpenMeteo_vs_GFS_2026-01-15_12Z",
                        "level_hPa": int(p),
                        "time": str(t_gfs),
                        "ref_T_K": float(t_ref[i]),
                        "test_T_K": float(t_test[i]),
                        "ref_RHi_pct": float(rhi_ref[i]),
                        "test_RHi_pct": float(rhi_test[i]),
                        "ref_issr": int(c_ref["issr_satisfied"]),
                        "test_issr": int(c_test["issr_satisfied"]),
                        "ref_sac": int(c_ref["sac_satisfied"]),
                        "test_sac": int(c_test["sac_satisfied"]),
                    }
                )

    df_det = pd.DataFrame(detail_rows)
    df_det.to_csv(os.path.join(EXP_DIR, "weather_validation_details.csv"), index=False)

    summary_rows = []
    for (comp, lvl), grp in list(df_det.groupby(["comparison", "level_hPa"])) + [
        ((comp, "ALL"), grp) for comp, grp in df_det.groupby("comparison")
    ]:
        t_err = grp["test_T_K"] - grp["ref_T_K"]
        r_err = grp["test_RHi_pct"] - grp["ref_RHi_pct"]
        summary_rows.append(
            {
                "comparison": comp,
                "level_hPa": str(lvl),
                "n_points": len(grp),
                "T_bias_K": round(float(t_err.mean()), 3),
                "T_MAE_K": round(float(t_err.abs().mean()), 3),
                "T_RMSE_K": round(float(np.sqrt((t_err**2).mean())), 3),
                "RHi_bias_pct": round(float(r_err.mean()), 2),
                "RHi_MAE_pct": round(float(r_err.abs().mean()), 2),
                "RHi_RMSE_pct": round(float(np.sqrt((r_err**2).mean())), 2),
                "ISSR_acc": round(float(accuracy_score(grp["ref_issr"], grp["test_issr"])), 4),
                "ISSR_prec": round(float(precision_score(grp["ref_issr"], grp["test_issr"], zero_division=0)), 4),
                "ISSR_rec": round(float(recall_score(grp["ref_issr"], grp["test_issr"], zero_division=0)), 4),
                "ISSR_f1": round(float(f1_score(grp["ref_issr"], grp["test_issr"], zero_division=0)), 4),
                "SAC_acc": round(float(accuracy_score(grp["ref_sac"], grp["test_sac"])), 4),
            }
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(EXP_DIR, "weather_validation_summary.csv"), index=False)
    print(df_sum[df_sum["level_hPa"] == "ALL"].to_string(index=False))
    return df_det, df_sum


# ── Stage 4: 4D CoCiP Simulations & FL290–FL430 Route Trade-offs ────────────
def _eval_cocip_case(
    met: MetDataset,
    rad: MetDataset,
    corridor_name: str,
    lons: np.ndarray,
    lats: np.ndarray,
    alt_ft: float,
    t0: pd.Timestamp,
    aircraft: str,
    weather_source: str,
    flight_case_id: str,
    rhi_adj: float = 0.97,
) -> dict:
    df = pd.DataFrame(
        {
            "longitude": lons,
            "latitude": lats,
            "altitude_ft": np.full(len(lons), float(alt_ft)),
            "time": pd.date_range(t0, periods=len(lons), freq="3min"),
        }
    )
    fl = build_flight_from_trajectory(df, flight_case_id, aircraft)
    fl = estimate_fuel_and_co2(fl, aircraft)
    co2_kg = float(fl["co2_kg"].sum())
    fuel_kg = co2_kg / 3.16

    fl_r = fl.resample_and_fill(freq="1min", drop=False)
    fl_r = _inject_cocip_aircraft_vars(fl_r, aircraft)

    status = "ok"
    ef_J = 0.0
    sac_wpts = 0
    total_wpts = len(fl_r.dataframe)
    t_mean = t_min = rhi_mean = rhi_max = wind_ms = np.nan
    n_segs = 0
    max_age_h = 0.0

    try:
        model = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling(rhi_adj=rhi_adj))
        out = model.eval(source=fl_r).dataframe
        ef_J = float(np.nansum(out["ef"].values)) if "ef" in out.columns else 0.0
        sac_wpts = int((out["sac"] > 0).sum()) if "sac" in out.columns else 0
        total_wpts = len(out)
        if "air_temperature" in out.columns:
            t_mean = float(np.nanmean(out["air_temperature"].values))
            t_min = float(np.nanmin(out["air_temperature"].values))
        if "rhi" in out.columns:
            rhi_mean = float(np.nanmean(out["rhi"].values) * 100.0)
            rhi_max = float(np.nanmax(out["rhi"].values) * 100.0)
        if {"eastward_wind", "northward_wind"}.issubset(out.columns):
            wind_ms = float(np.nanmean(np.hypot(out["eastward_wind"].values, out["northward_wind"].values)))
        elif {"u_wind", "v_wind"}.issubset(out.columns):
            wind_ms = float(np.nanmean(np.hypot(out["u_wind"].values, out["v_wind"].values)))
        else:
            try:
                u_arr = fl_r.intersect_met(met["eastward_wind"])
                v_arr = fl_r.intersect_met(met["northward_wind"])
                wind_ms = float(np.nanmean(np.hypot(u_arr, v_arr)))
            except Exception:
                wind_ms = np.nan
        if model.contrail is not None and not model.contrail.empty:
            n_segs = len(model.contrail)
            if "age" in model.contrail.columns:
                max_age_h = float(model.contrail["age"].dt.total_seconds().max() / 3600.0)
    except Exception as exc:
        status = f"failed: {exc}"

    return {
        "flight_case_id": flight_case_id,
        "weather_source": weather_source,
        "corridor": corridor_name,
        "aircraft": aircraft,
        "dep_utc": str(t0),
        "dep_hour_utc": t0.hour + t0.minute / 60.0,
        "alt_ft": int(alt_ft),
        "FL": f"FL{int(alt_ft) // 100}",
        "rhi_adj": rhi_adj,
        "co2_kg": round(co2_kg, 1),
        "fuel_kg": round(fuel_kg, 1),
        "ef_J": ef_J,
        "ef_1e12_J": round(ef_J / 1e12, 4),
        "warming": int(ef_J > 0.0),
        "sac_wpts": sac_wpts,
        "total_wpts": total_wpts,
        "sac_pct": round(100.0 * sac_wpts / max(total_wpts, 1), 1),
        "n_contrail_segs": n_segs,
        "max_age_h": round(max_age_h, 2),
        "amb_T_mean_K": round(t_mean, 2) if np.isfinite(t_mean) else np.nan,
        "amb_T_min_K": round(t_min, 2) if np.isfinite(t_min) else np.nan,
        "amb_RHi_mean_pct": round(rhi_mean, 2) if np.isfinite(rhi_mean) else np.nan,
        "amb_RHi_max_pct": round(rhi_max, 2) if np.isfinite(rhi_max) else np.nan,
        "amb_wind_m_s": round(wind_ms, 2) if np.isfinite(wind_ms) else np.nan,
        "status": status,
    }


def run_4d_cocip_experiments(om_grids: dict[str, xr.Dataset]) -> pd.DataFrame:
    print("\n=== STAGE 4: 4D CoCiP Simulations (Live Open-Meteo FL290-FL430 + ERA5 + GFS) ===")
    rows = []

    # 4a. Live Open-Meteo 4D CoCiP across all 3 corridors & FL290-FL430
    alt_bands = [29000, 33000, 35000, 37000, 39000, 41000, 43000]
    for c in CORRIDORS:
        ds_om = om_grids[c.name]
        met_om, rad_om = openmeteo_grid_to_cocip_met_and_rad(ds_om)
        t_base = pd.to_datetime(ds_om["time"].values).min().floor("h")
        min_lon, min_lat, max_lon, max_lat = c.bbox
        lons = np.linspace(min_lon + 0.8, max_lon - 0.8, 25)
        lats = np.linspace(min_lat + 0.8, max_lat - 0.8, 25)

        for dep_offset_h in [0, 6, 12, 18]:
            t0 = t_base + pd.Timedelta(hours=dep_offset_h, minutes=15)
            for ac in ["A320", "A321", "B738"]:
                if dep_offset_h != 6 and ac != "A320":
                    continue  # full aircraft comparison at 06h, A320 across all 4 diurnal windows
                fc_id = f"OM_{c.origin_icao}-{c.dest_icao}_{ac}_h{dep_offset_h:02d}"
                for alt_ft in alt_bands:
                    rows.append(
                        _eval_cocip_case(
                            met_om, rad_om, c.name, lons, lats, alt_ft, t0, ac,
                            "OpenMeteo_Live_350_150hPa", fc_id, rhi_adj=0.97,
                        )
                    )

    # 4b. Cached Real ERA5 Monsoon (2026-08-01, FL310-FL410)
    era5_xr = load_cached_era5_xr()
    rad_era = build_rad_for_ds(era5_xr)
    era5_met_ds = era5_xr.drop_vars(["rhi_pct"], errors="ignore")
    era5_met_ds.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    met_era = MetDataset(era5_met_ds)
    met_era.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    lons_db = np.linspace(76.8, 72.9, 25)
    lats_db = np.linspace(28.3, 19.2, 25)
    for dep_str in ["00:30", "03:00", "06:00", "09:00", "12:00", "13:30"]:
        t0 = pd.Timestamp(f"2026-08-01 {dep_str}:00")
        for ac in ["A320", "A321"] if dep_str in ["03:00", "13:30"] else ["A320"]:
            fc_id = f"ERA5_VIDP-VABB_{ac}_{dep_str.replace(':','')}"
            for alt_ft in [31000, 33000, 35000, 37000, 39000, 41000]:
                rows.append(
                    _eval_cocip_case(
                        met_era, rad_era, "Delhi-Mumbai", lons_db, lats_db, alt_ft, t0, ac,
                        "ERA5_Monsoon_2026-08-01", fc_id, rhi_adj=0.97,
                    )
                )

    # 4c. Cached Real GFS Winter (2026-01-15 12Z, FL310-FL380)
    gfs_xr = load_cached_gfs_xr()
    rad_gfs = build_rad_for_ds(gfs_xr)
    gfs_met_ds = gfs_xr.drop_vars(["rhi_pct"], errors="ignore")
    gfs_met_ds.attrs.update({"provider": "NCEP", "dataset": "GFS", "product": "forecast"})
    met_gfs = MetDataset(gfs_met_ds)
    met_gfs.attrs.update({"provider": "NCEP", "dataset": "GFS", "product": "forecast"})
    t0_gfs = pd.Timestamp("2026-01-15 12:15:00")
    for ac in ["A320", "A321", "B738"]:
        fc_id = f"GFS_VIDP-VABB_{ac}_1215"
        for alt_ft in [31000, 33000, 35000, 37000, 38000]:
            rows.append(
                _eval_cocip_case(
                    met_gfs, rad_gfs, "Delhi-Mumbai", lons_db, lats_db, alt_ft, t0_gfs, ac,
                    "GFS_Winter_2026-01-15", fc_id, rhi_adj=0.97,
                )
            )

    df_cocip = pd.DataFrame(rows)
    df_cocip.to_csv(os.path.join(EXP_DIR, "cocip_all_runs.csv"), index=False)

    # Route trade-off summary for Live Open-Meteo A320 (diurnal mean across 4 windows)
    om_a320 = df_cocip[
        (df_cocip["weather_source"] == "OpenMeteo_Live_350_150hPa")
        & (df_cocip["aircraft"] == "A320")
        & (df_cocip["status"] == "ok")
    ]
    tradeoff = (
        om_a320.groupby(["corridor", "FL", "alt_ft"], as_index=False)
        .agg(
            mean_co2_kg=("co2_kg", "mean"),
            mean_fuel_kg=("fuel_kg", "mean"),
            mean_ef_J=("ef_J", "mean"),
            max_ef_J=("ef_J", "max"),
            mean_sac_pct=("sac_pct", "mean"),
            mean_RHi_pct=("amb_RHi_mean_pct", "mean"),
        )
        .sort_values(["corridor", "alt_ft"])
    )
    tradeoff.to_csv(os.path.join(EXP_DIR, "route_tradeoff_fl290_fl430.csv"), index=False)
    ok_cnt = int((df_cocip["status"] == "ok").sum())
    print(f"CoCiP runs complete: {ok_cnt}/{len(df_cocip)} succeeded.")
    print("\nLive Open-Meteo FL290-FL430 Mean Trade-off (A320):")
    print(tradeoff.to_string(index=False))
    return df_cocip


# ── Stage 5: Non-Leaky Flight-Grouped ML Surrogate ──────────────────────────
def run_ml_surrogate(df_cocip: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== STAGE 5: Flight-Grouped ML Surrogate (Zero Leakage) ===")
    df = df_cocip[(df_cocip["status"] == "ok")].dropna(
        subset=["amb_T_mean_K", "amb_RHi_mean_pct", "ef_1e12_J"]
    ).copy()

    # Encode categorical context cleanly
    corridor_map = {c.name: i for i, c in enumerate(CORRIDORS)}
    ac_map = {"A320": 0, "A321": 1, "B738": 2}
    df["corridor_id"] = df["corridor"].map(corridor_map).fillna(0).astype(int)
    df["aircraft_id"] = df["aircraft"].map(ac_map).fillna(0).astype(int)
    df["dep_sin"] = np.sin(2 * np.pi * df["dep_hour_utc"] / 24.0)
    df["dep_cos"] = np.cos(2 * np.pi * df["dep_hour_utc"] / 24.0)

    feature_cols = [
        "corridor_id",
        "aircraft_id",
        "alt_ft",
        "dep_sin",
        "dep_cos",
        "co2_kg",
        "amb_T_mean_K",
        "amb_T_min_K",
        "amb_RHi_mean_pct",
        "amb_RHi_max_pct",
        "sac_wpts",
        "sac_pct",
    ]
    if "amb_wind_m_s" in df.columns and df["amb_wind_m_s"].notna().all():
        feature_cols.append("amb_wind_m_s")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y_reg = df["ef_1e12_J"].to_numpy(dtype=np.float64)
    y_cls = df["warming"].to_numpy(dtype=int)
    groups = df["flight_case_id"].to_numpy()

    gkf = GroupKFold(n_splits=5)

    reg_models = {
        "Ridge (Baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(max_depth=5, random_state=42),
        "MLPRegressor (64-32)": make_pipeline(
            StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)
        ),
    }

    ml_rows = []
    oof_preds = {}
    for name, mdl in reg_models.items():
        oof = np.zeros(len(df), dtype=np.float64)
        for tr, te in gkf.split(X, y_reg, groups):
            mdl.fit(X[tr], y_reg[tr])
            oof[te] = mdl.predict(X[te])
        oof_preds[name] = oof
        ml_rows.append(
            {
                "task": "Regression_EF_1e12_J",
                "model": name,
                "n_samples": len(df),
                "n_groups": len(np.unique(groups)),
                "MAE": round(float(mean_absolute_error(y_reg, oof)), 4),
                "RMSE": round(float(root_mean_squared_error(y_reg, oof)), 4),
                "R2": round(float(r2_score(y_reg, oof)), 4),
                "F1": np.nan,
                "ROC_AUC": np.nan,
                "PR_AUC": np.nan,
            }
        )

    # Classification (only if both classes exist across groups)
    if len(np.unique(y_cls)) >= 2:
        cls_models = {
            "LogisticRegression (Baseline)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
            "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=42),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(max_depth=5, random_state=42),
        }
        for name, mdl in cls_models.items():
            oof_prob = np.zeros(len(df), dtype=np.float64)
            oof_hat = np.zeros(len(df), dtype=int)
            for tr, te in gkf.split(X, y_cls, groups):
                if len(np.unique(y_cls[tr])) < 2:
                    oof_prob[te] = y_cls[tr].mean()
                    oof_hat[te] = int(y_cls[tr].mean() >= 0.5)
                else:
                    mdl.fit(X[tr], y_cls[tr])
                    oof_prob[te] = mdl.predict_proba(X[te])[:, 1]
                    oof_hat[te] = (oof_prob[te] >= 0.5).astype(int)
            ml_rows.append(
                {
                    "task": "Classification_Warming_EF_gt_0",
                    "model": name,
                    "n_samples": len(df),
                    "n_groups": len(np.unique(groups)),
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "R2": np.nan,
                    "F1": round(float(f1_score(y_cls, oof_hat, zero_division=0)), 4),
                    "ROC_AUC": round(float(roc_auc_score(y_cls, oof_prob)), 4),
                    "PR_AUC": round(float(average_precision_score(y_cls, oof_prob)), 4),
                }
            )

    df_ml = pd.DataFrame(ml_rows)
    df_ml.to_csv(os.path.join(EXP_DIR, "ml_surrogate_results.csv"), index=False)
    print(df_ml.to_string(index=False))

    # Fit best regressor on full dataset & persist bundle
    best_reg_name = df_ml[df_ml["task"] == "Regression_EF_1e12_J"].sort_values("R2", ascending=False).iloc[0]["model"]
    best_reg = reg_models[best_reg_name]
    best_reg.fit(X, y_reg)

    oof_df = df[["flight_case_id", "weather_source", "corridor", "FL", "ef_1e12_J"]].copy()
    oof_df["pred_ef_1e12_J"] = oof_preds[best_reg_name]
    oof_df.to_csv(os.path.join(EXP_DIR, "ml_surrogate_oof_predictions.csv"), index=False)

    with open(os.path.join(EXP_DIR, "ef_surrogate_bundle.pkl"), "wb") as f:
        pickle.dump(
            {
                "model_name": best_reg_name,
                "model": best_reg,
                "feature_cols": feature_cols,
                "corridor_map": corridor_map,
                "ac_map": ac_map,
            },
            f,
        )
    return df_ml, oof_df


# ── Stage 6: Diagnostic Figures ─────────────────────────────────────────────
def generate_figures(
    matched_live: pd.DataFrame,
    val_det: pd.DataFrame,
    val_sum: pd.DataFrame,
    df_cocip: pd.DataFrame,
    oof_df: pd.DataFrame,
):
    print("\n=== STAGE 6: Generating Figures ===")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 10})

    # Fig 1: Open-Meteo vs ERA5 validation by pressure level
    sub_era = val_sum[(val_sum["comparison"] == "OpenMeteo_vs_ERA5_2026-08-01") & (val_sum["level_hPa"] != "ALL")].copy()
    sub_era["lvl_num"] = sub_era["level_hPa"].astype(int)
    sub_era = sub_era.sort_values("lvl_num", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(sub_era["T_bias_K"], sub_era["lvl_num"], "o-", label="Bias (OM - ERA5)")
    axes[0].plot(sub_era["T_RMSE_K"], sub_era["lvl_num"], "s--", label="RMSE")
    axes[0].axvline(0, color="gray", lw=0.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Temperature Error (K)")
    axes[0].set_ylabel("Pressure Level (hPa)")
    axes[0].set_title("Open-Meteo vs ERA5: Temperature")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(sub_era["RHi_bias_pct"], sub_era["lvl_num"], "o-", label="Bias (OM - ERA5)")
    axes[1].plot(sub_era["RHi_RMSE_pct"], sub_era["lvl_num"], "s--", label="RMSE")
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("RHi Error (%)")
    axes[1].set_title("Open-Meteo vs ERA5: RHi (2026-08-01)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_openmeteo_vs_era5_validation.png"))
    plt.close(fig)

    # Fig 2: Live matched OpenSky flights (>40k ft highlighted)
    if not matched_live.empty and matched_live["in_weather_domain"].any():
        in_d = matched_live[matched_live["in_weather_domain"] == True].copy()
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        colors = np.where(in_d["persistent_contrail"], "red", np.where(in_d["sac_satisfied"], "orange", "steelblue"))
        ax.scatter(in_d["matched_RHi_pct"], in_d["altitude_ft"], c=colors, alpha=0.75, edgecolors="k", lw=0.4)
        ax.axvline(100.0, color="red", ls="--", lw=1.0, label="ISSR Threshold (RHi = 100%)")
        ax.axhline(40000.0, color="purple", ls=":", lw=1.2, label="40,000 ft")
        ax.set_xlabel("Matched Live Open-Meteo RHi (%)")
        ax.set_ylabel("Aircraft Altitude (ft)")
        ax.set_title(f"Live Indian Corridor Aircraft ({len(in_d)} matched via OpenSky + Open-Meteo)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig2_live_corridor_flights.png"))
        plt.close(fig)

    # Fig 3: Live Open-Meteo FL290-FL430 Trade-off
    om_sub = df_cocip[(df_cocip["weather_source"] == "OpenMeteo_Live_350_150hPa") & (df_cocip["aircraft"] == "A320")]
    if not om_sub.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for cor, grp in om_sub.groupby("corridor"):
            agg = grp.groupby("alt_ft", as_index=False).agg(ef=("ef_1e12_J", "mean"), co2=("co2_kg", "mean"))
            ax.plot(agg["alt_ft"], agg["ef"], "o-", label=f"{cor} (EF)")
        ax.axhline(0, color="gray", ls="--", lw=0.9)
        ax.axvline(40000, color="purple", ls=":", lw=1.0, label="40,000 ft")
        ax.set_xlabel("Cruise Altitude (ft)")
        ax.set_ylabel("Mean Contrail Energy Forcing (10^12 J)")
        ax.set_title("Live Open-Meteo (350–150 hPa) CoCiP EF Across FL290–FL430 (A320)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_cocip_fl290_fl430_tradeoff.png"))
        plt.close(fig)

    # Fig 4: ML Surrogate Parity Plot
    if not oof_df.empty:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.scatter(oof_df["ef_1e12_J"], oof_df["pred_ef_1e12_J"], alpha=0.65, edgecolors="k", lw=0.4)
        lims = [
            min(oof_df["ef_1e12_J"].min(), oof_df["pred_ef_1e12_J"].min()),
            max(oof_df["ef_1e12_J"].max(), oof_df["pred_ef_1e12_J"].max()),
        ]
        ax.plot(lims, lims, "r--", lw=1.2, label="1:1 Parity")
        ax.set_xlabel("Actual CoCiP EF (10^12 J)")
        ax.set_ylabel("GroupKFold OOF Predicted EF (10^12 J)")
        ax.set_title("Flight-Grouped ML Surrogate Out-of-Fold Parity")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig4_ml_surrogate_parity.png"))
        plt.close(fig)


def main():
    matched_live, om_grids = run_live_collection_and_matching()
    val_det, val_sum = run_weather_validation()
    df_cocip = run_4d_cocip_experiments(om_grids)
    df_ml, oof_df = run_ml_surrogate(df_cocip)
    generate_figures(matched_live, val_det, val_sum, df_cocip, oof_df)
    print("\nALL RESEARCH PIPELINE STAGES COMPLETE.")


if __name__ == "__main__":
    main()
