"""
physics/data_matching.py
========================
Spatiotemporal and vertical matching between aircraft trajectories and
4D pressure-level weather grids (Open-Meteo, ERA5, or GFS).

Steps per flight point (latitude, longitude, altitude_m, time):
  1. Interpolate the 4D weather dataset linearly in (time, latitude, longitude)
     at every pressure level (keeping missing points as NaN, never zero).
  2. Determine altitude at each pressure level from `geopotential_height_m`
     (or `geopotential / g`, or ICAO ISA altitude fallback if z is unavailable).
  3. Linearly interpolate air_temperature (K), rhi_pct (%), eastward_wind (m/s),
     northward_wind (m/s), and pressure (hPa) to the aircraft's exact altitude
     (supporting up to 150 hPa / ~46,000 ft).
  4. Evaluate Schmidt-Appleman Criterion (SAC), ISSR (RHi >= 100%), and
     contrail persistence classification via physics.thermo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from physics.thermo import (
    G_ACCEL,
    classify_contrail_condition,
    pressure_to_isa_altitude_ft,
    specific_humidity_to_rhi_pct,
)


def _ensure_rhi_and_height(ds: xr.Dataset) -> xr.Dataset:
    """Ensure `rhi_pct` (%) and `geopotential_height_m` (m) exist on `ds`."""
    out = ds
    if "rhi_pct" not in out and {"specific_humidity", "air_temperature"}.issubset(out.data_vars):
        p_3d = out["level"].broadcast_like(out["air_temperature"])
        rhi = specific_humidity_to_rhi_pct(
            out["specific_humidity"].values,
            out["air_temperature"].values,
            p_3d.values,
        )
        out = out.assign(rhi_pct=(out["air_temperature"].dims, rhi))

    if "geopotential_height_m" not in out:
        if "geopotential" in out:
            out = out.assign(geopotential_height_m=out["geopotential"] / G_ACCEL)
        else:
            isa_m = pressure_to_isa_altitude_ft(out["level"].values) * 0.3048
            gh = xr.DataArray(isa_m, coords={"level": out["level"]}, dims=["level"]).broadcast_like(out["air_temperature"])
            out = out.assign(geopotential_height_m=gh)

    return out


def match_flights_to_weather_grid(
    flights_df: pd.DataFrame,
    weather_ds: xr.Dataset,
    eta: float = 0.36,
) -> pd.DataFrame:
    """Match each row of `flights_df` to `weather_ds` in (lat, lon, alt, time).

    Required columns in `flights_df`: `latitude`, `longitude`, and either
    `altitude_m` or `altitude_ft` (optional `time`; defaults to nearest grid time).
    Missing/out-of-bounds points remain NaN (never filled with 0).
    """
    if flights_df is None or flights_df.empty:
        return pd.DataFrame()

    df = flights_df.copy().reset_index(drop=True)
    if "altitude_m" not in df.columns:
        df["altitude_m"] = pd.to_numeric(df["altitude_ft"], errors="coerce") * 0.3048
    if "altitude_ft" not in df.columns:
        df["altitude_ft"] = pd.to_numeric(df["altitude_m"], errors="coerce") / 0.3048

    ds = _ensure_rhi_and_height(weather_ds).sortby(["level", "latitude", "longitude", "time"])

    grid_times = pd.to_datetime(ds["time"].values)
    if "time" in df.columns:
        req_times = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_localize(None)
    else:
        req_times = pd.Series([grid_times[0]] * len(df))

    # Clamp time only within valid dataset bounds if single snapshot, else mark out-of-range
    t_min, t_max = grid_times.min(), grid_times.max()
    lat_min, lat_max = float(ds["latitude"].min()), float(ds["latitude"].max())
    lon_min, lon_max = float(ds["longitude"].min()), float(ds["longitude"].max())

    levels = ds["level"].values.astype(np.float64)

    n = len(df)
    matched_T = np.full(n, np.nan, dtype=np.float64)
    matched_RHi = np.full(n, np.nan, dtype=np.float64)
    matched_P = np.full(n, np.nan, dtype=np.float64)
    matched_U = np.full(n, np.nan, dtype=np.float64)
    matched_V = np.full(n, np.nan, dtype=np.float64)
    in_domain = np.zeros(n, dtype=bool)
    sac_list, issr_list, pers_list, cat_list, tsac_list = [], [], [], [], []

    for i in range(n):
        la = float(df.at[i, "latitude"])
        lo = float(df.at[i, "longitude"])
        alt_m = float(df.at[i, "altitude_m"])
        tm = req_times.iloc[i]

        if pd.isna(la) or pd.isna(lo) or pd.isna(alt_m) or pd.isna(tm):
            res = classify_contrail_condition(np.nan, np.nan, np.nan, eta=eta)
            sac_list.append(res["sac_satisfied"])
            issr_list.append(res["issr_satisfied"])
            pers_list.append(res["persistent_contrail"])
            cat_list.append(res["category"])
            tsac_list.append(res["t_sac_crit_K"])
            continue

        if not (lat_min <= la <= lat_max and lon_min <= lo <= lon_max and t_min <= tm <= t_max):
            res = classify_contrail_condition(np.nan, np.nan, np.nan, eta=eta)
            sac_list.append(res["sac_satisfied"])
            issr_list.append(res["issr_satisfied"])
            pers_list.append(res["persistent_contrail"])
            cat_list.append("Out of Weather Domain")
            tsac_list.append(res["t_sac_crit_K"])
            continue

        prof = ds.interp(latitude=la, longitude=lo, time=tm, method="linear")
        alts_m = prof["geopotential_height_m"].values.astype(np.float64)
        temps = prof["air_temperature"].values.astype(np.float64)
        rhis = prof["rhi_pct"].values.astype(np.float64)
        us = prof["eastward_wind"].values.astype(np.float64) if "eastward_wind" in prof else np.full_like(alts_m, np.nan)
        vs = prof["northward_wind"].values.astype(np.float64) if "northward_wind" in prof else np.full_like(alts_m, np.nan)

        valid = np.isfinite(alts_m) & np.isfinite(temps) & np.isfinite(rhis)
        if valid.sum() < 2:
            res = classify_contrail_condition(np.nan, np.nan, np.nan, eta=eta)
            sac_list.append(res["sac_satisfied"])
            issr_list.append(res["issr_satisfied"])
            pers_list.append(res["persistent_contrail"])
            cat_list.append(res["category"])
            tsac_list.append(res["t_sac_crit_K"])
            continue

        order = np.argsort(alts_m[valid])
        z_sorted = alts_m[valid][order]
        if alt_m < z_sorted[0] or alt_m > z_sorted[-1]:
            res = classify_contrail_condition(np.nan, np.nan, np.nan, eta=eta)
            sac_list.append(res["sac_satisfied"])
            issr_list.append(res["issr_satisfied"])
            pers_list.append(res["persistent_contrail"])
            cat_list.append("Outside Vertical Grid")
            tsac_list.append(res["t_sac_crit_K"])
            continue

        in_domain[i] = True
        matched_T[i] = float(np.interp(alt_m, z_sorted, temps[valid][order]))
        matched_RHi[i] = float(np.interp(alt_m, z_sorted, rhis[valid][order]))
        matched_P[i] = float(np.interp(alt_m, z_sorted, levels[valid][order]))
        if np.all(np.isfinite(us[valid])):
            matched_U[i] = float(np.interp(alt_m, z_sorted, us[valid][order]))
        if np.all(np.isfinite(vs[valid])):
            matched_V[i] = float(np.interp(alt_m, z_sorted, vs[valid][order]))

        res = classify_contrail_condition(matched_T[i], matched_RHi[i], matched_P[i], eta=eta)
        sac_list.append(res["sac_satisfied"])
        issr_list.append(res["issr_satisfied"])
        pers_list.append(res["persistent_contrail"])
        cat_list.append(res["category"])
        tsac_list.append(res["t_sac_crit_K"])

    df["in_weather_domain"] = in_domain
    df["matched_pressure_hPa"] = np.round(matched_P, 2)
    df["matched_T_K"] = np.round(matched_T, 2)
    df["matched_T_C"] = np.round(matched_T - 273.15, 2)
    df["matched_RHi_pct"] = np.round(matched_RHi, 2)
    df["matched_u_m_s"] = np.round(matched_U, 2)
    df["matched_v_m_s"] = np.round(matched_V, 2)
    df["t_sac_crit_K"] = tsac_list
    df["sac_satisfied"] = sac_list
    df["issr_satisfied"] = issr_list
    df["persistent_contrail"] = pers_list
    df["contrail_category"] = cat_list
    return df
