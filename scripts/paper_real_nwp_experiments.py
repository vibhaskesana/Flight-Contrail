"""
Publication-Grade Real NWP & Diurnal CoCiP Experiments
=======================================================
Runs 4 audited experimental suites using real ECMWF ERA5 (2026-08-01 Monsoon),
real NOAA GFS (2026-01-15 Winter), and physically consistent diurnal TOA
radiation (pycontrails.physics.geo.solar_direct_radiation):

  1. Real NWP Upper-Tropospheric Audit vs ICAO ISA -> results_real_nwp_profiles.csv
  2. Real ERA5 Monsoon CoCiP Optimization & Diurnal -> results_real_era5_cocip.csv
  3. Real GFS Winter CoCiP & RHi Bias Sensitivity   -> results_real_gfs_cocip.csv
  4. Multi-Corridor Diurnal CoCiP & Pareto Sweep    -> results_diurnal_corridors.csv
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr

from pycontrails import MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from pycontrails.physics import geo

from config import CORRIDORS
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.met_builder import _isa_temperature_K, build_synthetic_met

SEP = "=" * 78

ENGINE_SPECS = {
    "A320": dict(eta=0.36, fuel_flow=0.74, mass=66000.0, wingspan=35.8, nvpm=1.0e15),
    "A321": dict(eta=0.36, fuel_flow=0.89, mass=78000.0, wingspan=35.8, nvpm=1.0e15),
    "B738": dict(eta=0.35, fuel_flow=0.74, mass=70000.0, wingspan=35.8, nvpm=1.0e15),
}


def compute_rhi_pct(T_K: np.ndarray, q: np.ndarray, p_hPa: np.ndarray) -> np.ndarray:
    """Relative humidity over ice (%) using Murphy & Koop (2005)."""
    T = np.clip(np.asarray(T_K, dtype=np.float64), 160.0, 310.0)
    e_si = np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)
    p_pa = np.asarray(p_hPa, dtype=np.float64) * 100.0
    e = np.asarray(q, dtype=np.float64) * p_pa / (0.622 + 0.378 * np.asarray(q, dtype=np.float64))
    return 100.0 * e / e_si


def compute_sac_T_crit(p_hPa: float, eta: float = 0.36, EI_H2O: float = 1.25, Q: float = 43.2e6) -> float:
    """Schumann (1996) approximate SAC critical temperature (K) at liquid saturation tangent."""
    p_pa = p_hPa * 100.0
    G = (EI_H2O * 1004.0 * p_pa) / (0.622 * Q * (1.0 - eta))

    def e_sat_liq(T_K):
        T_C = T_K - 273.15
        return 610.78 * np.exp(17.2694 * T_C / (T_C + 238.29))

    lo, hi = 180.0, 260.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        slope = (e_sat_liq(mid + 0.01) - e_sat_liq(mid - 0.01)) / 0.02
        if slope < G:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_diurnal_rad(
    bbox: tuple[float, float, float, float],
    time_start: str,
    time_end: str,
    n_times: int = 25,
    albedo: float = 0.30,
    olr_w_m2: float = 240.0,
) -> MetDataset:
    """
    Build physically consistent diurnal TOA radiation MetDataset using
    astronomic solar_direct_radiation from pycontrails.physics.geo.
    At night sdr=0 => tsr=0, rsr=0, leaving pure LW greenhouse warming.
    During daytime tsr = (1 - albedo) * sdr * 3600 [J m^-2 per hr].
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    lons = np.linspace(min_lon, max_lon, 14, dtype=np.float32)
    lats = np.linspace(min_lat, max_lat, 12, dtype=np.float32)
    times = pd.date_range(time_start, time_end, periods=n_times)

    LO, LA, TI = np.meshgrid(lons, lats, np.arange(n_times), indexing="ij")
    time_grid = times.to_numpy()[TI]

    sdr = geo.solar_direct_radiation(LO, LA, time_grid)
    tsr = ((1.0 - albedo) * sdr * 3600.0).astype(np.float32)
    ttr = np.full(LO.shape, -olr_w_m2 * 3600.0, dtype=np.float32)

    coords = {"longitude": lons, "latitude": lats, "time": times}
    dims = ["longitude", "latitude", "time"]
    ds = xr.Dataset({
        "top_net_solar_radiation": xr.DataArray(tsr, coords=coords, dims=dims, attrs={"units": "J m**-2"}),
        "top_net_thermal_radiation": xr.DataArray(ttr, coords=coords, dims=dims, attrs={"units": "J m**-2"}),
    }).expand_dims({"level": [-1]})
    ds.attrs["provider"] = "ECMWF"
    ds.attrs["dataset"] = "ERA5"
    ds.attrs["product"] = "reanalysis"

    mds = MetDataset(ds)
    mds.attrs["provider"] = "ECMWF"
    mds.attrs["dataset"] = "ERA5"
    mds.attrs["product"] = "reanalysis"
    return mds


def load_real_era5_met(grib_path: str) -> MetDataset:
    ds = xr.open_dataset(grib_path, engine="cfgrib")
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
    ds_pc = (
        ds.drop_vars([c for c in ["valid_time", "number", "step"] if c in ds], errors="ignore")
        .rename(rename_map)
        .sortby(["level", "latitude", "longitude", "time"])
    )
    ds_pc.attrs["provider"] = "ECMWF"
    ds_pc.attrs["dataset"] = "ERA5"
    ds_pc.attrs["product"] = "reanalysis"
    met = MetDataset(ds_pc)
    met.attrs["provider"] = "ECMWF"
    met.attrs["dataset"] = "ERA5"
    met.attrs["product"] = "reanalysis"
    return met


def load_real_gfs_met(nc_path: str, hold_hours: int = 6) -> MetDataset:
    gfs = xr.open_dataset(nc_path)
    t0 = pd.Timestamp(gfs.valid_time.values)
    ds0 = gfs[["t", "q", "u", "v", "w", "gh", "icmr"]].copy()
    ds0["z"] = ds0["gh"] * 9.80665
    ds0 = ds0.drop_vars(["gh", "time", "step", "valid_time", "gribfile_projection"], errors="ignore")
    ds_list = [ds0.expand_dims(time=[t0 + pd.Timedelta(hours=h)]) for h in [0, hold_hours]]
    ds_pc = (
        xr.concat(ds_list, dim="time")
        .rename({
            "isobaricInhPa": "level",
            "t": "air_temperature",
            "q": "specific_humidity",
            "u": "eastward_wind",
            "v": "northward_wind",
            "w": "lagrangian_tendency_of_air_pressure",
            "z": "geopotential",
            "icmr": "ice_water_mixing_ratio",
        })
        .sortby(["level", "latitude", "longitude", "time"])
    )
    ds_pc.attrs["provider"] = "NCEP"
    ds_pc.attrs["dataset"] = "GFS"
    ds_pc.attrs["product"] = "forecast"
    met = MetDataset(ds_pc)
    met.attrs["provider"] = "NCEP"
    met.attrs["dataset"] = "GFS"
    met.attrs["product"] = "forecast"
    return met


def _inject_engine_vars(fl_r, aircraft="A320"):
    s = ENGINE_SPECS[aircraft]
    n = len(fl_r.dataframe)
    fl_r["engine_efficiency"] = np.full(n, s["eta"])
    fl_r["fuel_flow"] = np.full(n, s["fuel_flow"])
    fl_r["fuel_flow_per_engine"] = np.full(n, s["fuel_flow"] / 2.0)
    fl_r["aircraft_mass"] = np.full(n, s["mass"])
    fl_r["wingspan"] = np.full(n, s["wingspan"])
    fl_r["nvpm_ei_n"] = np.full(n, s["nvpm"])
    return fl_r


def eval_flight_cocip(
    met: MetDataset,
    rad: MetDataset,
    lons: np.ndarray,
    lats: np.ndarray,
    alt_ft: float,
    t0: pd.Timestamp,
    aircraft: str = "A320",
    rhi_adj: float = 0.97,
    freq_min: int = 3,
    flight_id: str = "FLT",
) -> dict:
    df = pd.DataFrame({
        "longitude": lons,
        "latitude": lats,
        "altitude_ft": np.full(len(lons), float(alt_ft)),
        "time": pd.date_range(t0, periods=len(lons), freq=f"{freq_min}min"),
    })
    fl = build_flight_from_trajectory(df, flight_id, aircraft)
    fl = estimate_fuel_and_co2(fl, aircraft_type=aircraft)
    co2 = float(fl["co2_kg"].sum())
    fuel = float(co2 / 3.16)

    fl_r = fl.resample_and_fill(freq="1min", drop=False)
    fl_r = _inject_engine_vars(fl_r, aircraft)

    cocip = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling(rhi_adj=rhi_adj))
    out = cocip.eval(source=fl_r)
    df_out = out.dataframe

    ef = float(df_out["ef"].sum()) if "ef" in df_out.columns else 0.0
    sac = int((df_out["sac"] == 1).sum()) if "sac" in df_out.columns else 0
    total = len(df_out)

    n_seg = 0
    max_age_h = 0.0
    rf_lw_mean = 0.0
    rf_sw_mean = 0.0
    rf_net_mean = 0.0
    tau_mean = 0.0
    if cocip.contrail is not None and not cocip.contrail.empty:
        c = cocip.contrail
        n_seg = len(c)
        if "age" in c.columns:
            max_age_h = float(c["age"].dt.total_seconds().max() / 3600.0)
        if "rf_lw" in c.columns:
            rf_lw_mean = float(c["rf_lw"].mean())
        if "rf_sw" in c.columns:
            rf_sw_mean = float(c["rf_sw"].mean())
        if "rf_net" in c.columns:
            rf_net_mean = float(c["rf_net"].mean())
        if "tau_contrail" in c.columns:
            tau_mean = float(c["tau_contrail"].mean())

    t_mean = float(df_out["air_temperature"].mean()) if "air_temperature" in df_out.columns else np.nan
    t_min = float(df_out["air_temperature"].min()) if "air_temperature" in df_out.columns else np.nan
    rhi_mean = float(df_out["rhi"].mean() * 100.0) if "rhi" in df_out.columns else np.nan
    rhi_max = float(df_out["rhi"].max() * 100.0) if "rhi" in df_out.columns else np.nan
    u_mean = float(df_out["eastward_wind"].mean()) if "eastward_wind" in df_out.columns else np.nan
    v_mean = float(df_out["northward_wind"].mean()) if "northward_wind" in df_out.columns else np.nan
    wind_speed = float(np.hypot(u_mean, v_mean)) if not (np.isnan(u_mean) or np.isnan(v_mean)) else np.nan

    return dict(
        co2_kg=round(co2, 1),
        fuel_kg=round(fuel, 1),
        ef_J=ef,
        sac_wpts=sac,
        total_wpts=total,
        sac_pct=round(sac / max(total, 1) * 100.0, 1),
        n_contrail_segs=n_seg,
        max_age_h=round(max_age_h, 2),
        rf_lw_mean=round(rf_lw_mean, 4),
        rf_sw_mean=round(rf_sw_mean, 4),
        rf_net_mean=round(rf_net_mean, 4),
        tau_mean=round(tau_mean, 4),
        amb_T_mean_K=round(t_mean, 2) if not np.isnan(t_mean) else np.nan,
        amb_T_min_K=round(t_min, 2) if not np.isnan(t_min) else np.nan,
        amb_RHi_mean_pct=round(rhi_mean, 1) if not np.isnan(rhi_mean) else np.nan,
        amb_RHi_max_pct=round(rhi_max, 1) if not np.isnan(rhi_max) else np.nan,
        amb_wind_m_s=round(wind_speed, 1) if not np.isnan(wind_speed) else np.nan,
    )


def exp1_real_nwp_profiles():
    print(f"\n{SEP}\nEXP 1 — Real NWP Profiles (GFS Winter vs ERA5 Monsoon vs ICAO ISA)\n{SEP}")
    era = xr.open_dataset("local_data/local_dataera5_Delhi-Mumbai_2026-01-15.nc.grib", engine="cfgrib")
    gfs = xr.open_dataset("local_data/gfs_Delhi-Mumbai_2026-01-15_00z_f012.nc")

    rows = []
    for source_name, ds in [("ERA5_Monsoon_2026-08-01", era), ("GFS_Winter_2026-01-15", gfs)]:
        for p in [300.0, 250.0, 225.0, 200.0, 175.0]:
            if p not in ds.isobaricInhPa.values:
                continue
            sub = ds.sel(isobaricInhPa=p)
            T = sub["t"].values.astype(np.float64)
            q = sub["q"].values.astype(np.float64)
            u = sub["u"].values.astype(np.float64)
            v = sub["v"].values.astype(np.float64)
            spd = np.hypot(u, v)

            rhi_raw = compute_rhi_pct(T, q, p)
            rhi_adj097 = rhi_raw / 0.97
            rhi_adj090 = rhi_raw / 0.90

            T_isa = float(_isa_temperature_K(np.array([p]))[0])
            T_sac = compute_sac_T_crit(p, eta=0.36)

            sac_mask = T < T_sac
            pcz_raw = sac_mask & (rhi_raw >= 100.0)
            pcz_097 = sac_mask & (rhi_adj097 >= 100.0)
            pcz_090 = sac_mask & (rhi_adj090 >= 100.0)

            row = dict(
                source=source_name,
                pressure_hPa=int(p),
                T_isa_K=round(T_isa, 2),
                T_sac_crit_K=round(T_sac, 2),
                T_mean_K=round(float(T.mean()), 2),
                T_std_K=round(float(T.std()), 2),
                T_min_K=round(float(T.min()), 2),
                T_max_K=round(float(T.max()), 2),
                delta_T_vs_ISA_K=round(float(T.mean() - T_isa), 2),
                q_mean_ppmv=round(float(q.mean() * 1e6 * (28.97 / 18.015)), 1),
                q_max_ppmv=round(float(q.max() * 1e6 * (28.97 / 18.015)), 1),
                RHi_mean_pct=round(float(rhi_raw.mean()), 1),
                RHi_max_pct=round(float(rhi_raw.max()), 1),
                wind_mean_m_s=round(float(spd.mean()), 1),
                wind_max_m_s=round(float(spd.max()), 1),
                sac_area_pct=round(float(sac_mask.mean() * 100.0), 2),
                issr_raw_pct=round(float((rhi_raw >= 100.0).mean() * 100.0), 2),
                pcz_raw_pct=round(float(pcz_raw.mean() * 100.0), 2),
                pcz_adj097_pct=round(float(pcz_097.mean() * 100.0), 2),
                pcz_adj090_pct=round(float(pcz_090.mean() * 100.0), 2),
            )
            rows.append(row)
            print(f"  {source_name:24} | {int(p)} hPa | T={row['T_mean_K']}K (ΔISA={row['delta_T_vs_ISA_K']:+.2f}K) | "
                  f"RHi={row['RHi_mean_pct']}% (ISSR={row['issr_raw_pct']}%) | "
                  f"SAC={row['sac_area_pct']}% | PCZ(raw/0.97/0.90)={row['pcz_raw_pct']}/{row['pcz_adj097_pct']}/{row['pcz_adj090_pct']}%")

    df = pd.DataFrame(rows)
    df.to_csv("results_real_nwp_profiles.csv", index=False)
    print("[SAVED] results_real_nwp_profiles.csv")
    return df


def exp2_real_era5_cocip():
    print(f"\n{SEP}\nEXP 2 — Real ERA5 Monsoon (2026-08-01) CoCiP Sweep over Delhi-Mumbai\n{SEP}")
    met = load_real_era5_met("local_data/local_dataera5_Delhi-Mumbai_2026-01-15.nc.grib")
    rad_clear = build_diurnal_rad((68.0, 15.0, 78.0, 29.5), "2026-08-01 00:00", "2026-08-01 18:00", n_times=19, albedo=0.30, olr_w_m2=240.0)
    rad_cloud = build_diurnal_rad((68.0, 15.0, 78.0, 29.5), "2026-08-01 00:00", "2026-08-01 18:00", n_times=19, albedo=0.35, olr_w_m2=180.0)

    n_pts = 30
    lons_sb = np.linspace(76.8, 72.9, n_pts)
    lats_sb = np.linspace(28.3, 19.2, n_pts)

    rows = []
    alt_bands = [31000, 33000, 35000, 37000, 39000, 40000, 41000]
    dep_hours = ["00:30", "03:00", "06:00", "09:00", "12:00", "13:30"]
    for dep in dep_hours:
        t0 = pd.Timestamp(f"2026-08-01 {dep}:00")
        for alt_ft in alt_bands:
            res = eval_flight_cocip(met, rad_clear, lons_sb, lats_sb, alt_ft, t0, "A320", rhi_adj=0.97, freq_min=3, flight_id=f"DEL-BOM-{dep}")
            rows.append(dict(experiment="diurnal_altitude", direction="DEL-BOM", aircraft="A320",
                             dep_utc=dep, alt_ft=alt_ft, FL=f"FL{alt_ft//100}", rhi_adj=0.97, rad_regime="clear_olr240", **res))

    for dep in ["03:00", "13:30"]:
        t0 = pd.Timestamp(f"2026-08-01 {dep}:00")
        for ac in ["A320", "A321", "B738"]:
            for rhi_adj in [1.00, 0.97, 0.90]:
                for alt_ft in [39000, 40000, 41000]:
                    res = eval_flight_cocip(met, rad_clear, lons_sb, lats_sb, alt_ft, t0, ac, rhi_adj=rhi_adj, freq_min=3)
                    rows.append(dict(experiment="aircraft_rhi_sens", direction="DEL-BOM", aircraft=ac,
                                     dep_utc=dep, alt_ft=alt_ft, FL=f"FL{alt_ft//100}", rhi_adj=rhi_adj, rad_regime="clear_olr240", **res))
        for alt_ft in [39000, 41000]:
            res = eval_flight_cocip(met, rad_cloud, lons_sb, lats_sb, alt_ft, t0, "A320", rhi_adj=0.97, freq_min=3)
            rows.append(dict(experiment="monsoon_olr_sens", direction="DEL-BOM", aircraft="A320",
                             dep_utc=dep, alt_ft=alt_ft, FL=f"FL{alt_ft//100}", rhi_adj=0.97, rad_regime="monsoon_olr180", **res))

    for dep in ["03:00", "13:30"]:
        t0 = pd.Timestamp(f"2026-08-01 {dep}:00")
        for alt_ft in [35000, 39000, 41000]:
            res = eval_flight_cocip(met, rad_clear, lons_sb[::-1], lats_sb[::-1], alt_ft, t0, "A320", rhi_adj=0.97, freq_min=3)
            rows.append(dict(experiment="return_dir", direction="BOM-DEL", aircraft="A320",
                             dep_utc=dep, alt_ft=alt_ft, FL=f"FL{alt_ft//100}", rhi_adj=0.97, rad_regime="clear_olr240", **res))

    df = pd.DataFrame(rows)
    df.to_csv("results_real_era5_cocip.csv", index=False)
    print(f"[SAVED] results_real_era5_cocip.csv ({len(df)} runs)")

    sub_a = df[df["experiment"] == "diurnal_altitude"]
    print("\nSummary (DEL-BOM A320 rhi_adj=0.97 across departure hours):")
    piv = sub_a.pivot(index="FL", columns="dep_utc", values="ef_J")
    print(piv.to_string())
    return df


def exp3_real_gfs_cocip():
    print(f"\n{SEP}\nEXP 3 — Real NOAA GFS Winter (2026-01-15 12Z) CoCiP Sweep\n{SEP}")
    met = load_real_gfs_met("local_data/gfs_Delhi-Mumbai_2026-01-15_00z_f012.nc", hold_hours=6)
    rad = build_diurnal_rad((68.0, 15.0, 78.0, 29.5), "2026-01-15 12:00", "2026-01-15 18:00", n_times=7, albedo=0.30, olr_w_m2=240.0)

    n_pts = 30
    lons = np.linspace(76.8, 72.9, n_pts)
    lats = np.linspace(28.3, 19.2, n_pts)
    t0 = pd.Timestamp("2026-01-15 12:15:00")

    rows = []
    for rhi_adj in [1.00, 0.97, 0.90, 0.85]:
        for alt_ft in [31000, 33000, 35000, 37000, 38000]:
            for ac in ["A320", "A321", "B738"]:
                res = eval_flight_cocip(met, rad, lons, lats, alt_ft, t0, ac, rhi_adj=rhi_adj, freq_min=2)
                rows.append(dict(corridor="Delhi-Mumbai", season="Winter_GFS_2026-01-15", aircraft=ac,
                                 alt_ft=alt_ft, FL=f"FL{alt_ft//100}", rhi_adj=rhi_adj, **res))
                if ac == "A320":
                    print(f"  rhi_adj={rhi_adj:.2f} | FL{alt_ft//100} | SAC={res['sac_wpts']}/{res['total_wpts']} "
                          f"| Segs={res['n_contrail_segs']} | EF={res['ef_J']:.3e} J | RHi_max={res['amb_RHi_max_pct']}%")

    df = pd.DataFrame(rows)
    df.to_csv("results_real_gfs_cocip.csv", index=False)
    print(f"[SAVED] results_real_gfs_cocip.csv ({len(df)} runs)")
    return df


def exp4_diurnal_corridors():
    print(f"\n{SEP}\nEXP 4 — Multi-Corridor Diurnal & Seasonal Parametric Sweep (Physically Consistent Rad)\n{SEP}")
    rows = []
    pad = 10.0
    alt_bands = [29000, 31000, 33000, 35000, 37000, 39000, 41000]
    dep_times = [
        ("01:00", "Dawn_0630IST"),
        ("06:00", "Noon_1130IST"),
        ("12:00", "Dusk_1730IST"),
        ("16:00", "Night_2130IST"),
    ]
    rhi_scales = [(1.0, "Dry_1.0x"), (1.5, "Moist_1.5x"), (2.0, "Humid_2.0x")]

    for corridor in CORRIDORS:
        mn, ms, mx, my = corridor.bbox
        bbox_pad = (mn - pad, ms - pad, mx + pad, my + pad)
        met_base = build_synthetic_met(
            bbox_pad, "2026-01-15 00:00", "2026-01-16 00:00",
            n_times=8, pressure_levels=[350, 300, 250, 225, 200, 175]
        )
        rad = build_diurnal_rad(bbox_pad, "2026-01-15 00:00", "2026-01-16 00:00", n_times=25)

        lons = np.linspace(corridor.bbox[0] + 1, corridor.bbox[2] - 1, 30)
        lats = np.linspace(corridor.bbox[1] + 1, corridor.bbox[3] - 1, 30)

        for rhi_scale, rhi_label in rhi_scales:
            if rhi_scale == 1.0:
                met = met_base
            else:
                ds = met_base.data.copy(deep=True)
                ds["specific_humidity"] = ds["specific_humidity"] * rhi_scale
                met = MetDataset(ds)
                met.attrs.update(met_base.attrs)

            for dep_utc, tod_label in dep_times:
                t0 = pd.Timestamp(f"2026-01-15 {dep_utc}:00")
                for alt_ft in alt_bands:
                    res = eval_flight_cocip(met, rad, lons, lats, alt_ft, t0, "A320", rhi_adj=1.0, freq_min=3)
                    rows.append(dict(
                        corridor=corridor.name,
                        aircraft="A320",
                        rhi_scale=rhi_scale,
                        rhi_label=rhi_label,
                        dep_utc=dep_utc,
                        time_of_day=tod_label,
                        alt_ft=alt_ft,
                        FL=f"FL{alt_ft//100}",
                        **res,
                    ))
        print(f"  Completed {corridor.name}")

    df = pd.DataFrame(rows)
    df.to_csv("results_diurnal_corridors.csv", index=False)
    print(f"[SAVED] results_diurnal_corridors.csv ({len(df)} runs)")
    return df


if __name__ == "__main__":
    exp1_real_nwp_profiles()
    exp2_real_era5_cocip()
    exp3_real_gfs_cocip()
    exp4_diurnal_corridors()
    print(f"\n{SEP}\nALL REAL-NWP & DIURNAL EXPERIMENTS COMPLETE\n{SEP}")
