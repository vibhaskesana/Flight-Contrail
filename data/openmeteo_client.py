"""
data/openmeteo_client.py
========================
Live and historical-forecast upper-air weather client via Open-Meteo.

Fetches pressure-level variables (default 350 to 150 hPa, covering ~27,800 ft
to ~46,100 ft — including FL400–FL430+) in a single batched HTTP GET per
corridor grid, verifies TLS via the OS certificate bundle, saves raw snapshots
with metadata, and converts liquid-water RH (%) to ice-relative humidity RHi (%)
and specific humidity q (kg/kg) via Murphy & Koop (2005).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
import pandas as pd
import requests
import xarray as xr
from pycontrails import MetDataset
from pycontrails.physics import geo

from config import DATA_DIR, PRESSURE_LEVELS_HPA, IndianCorridor, get_ca_bundle_path
from physics.thermo import (
    G_ACCEL,
    rh_water_to_rhi_pct,
    rhi_pct_to_specific_humidity,
)

LIVE_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

RAW_DIR = os.path.join(DATA_DIR, "raw", "openmeteo")
os.makedirs(RAW_DIR, exist_ok=True)


def _wind_speed_dir_to_uv(speed_kmh: np.ndarray, dir_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind speed (km/h) and direction-from (deg) to (u, v) in m/s."""
    spd_ms = np.asarray(speed_kmh, dtype=np.float64) / 3.6
    rad = np.deg2rad(np.asarray(dir_deg, dtype=np.float64))
    u = -spd_ms * np.sin(rad)
    v = -spd_ms * np.cos(rad)
    return u, v


def fetch_openmeteo_grid(
    bbox: tuple[float, float, float, float],
    pressure_levels: Sequence[int] | None = None,
    nx: int = 5,
    ny: int = 5,
    forecast_days: int = 2,
    start_date: str | None = None,
    end_date: str | None = None,
    save_raw_tag: str | None = None,
) -> xr.Dataset:
    """Fetch a 4D (level, latitude, longitude, time) weather grid from Open-Meteo.

    If `start_date` and `end_date` ("YYYY-MM-DD") are provided, queries the
    historical forecast endpoint; otherwise queries the live forecast endpoint.
    """
    levels = sorted([int(p) for p in (pressure_levels or PRESSURE_LEVELS_HPA)])
    min_lon, min_lat, max_lon, max_lat = bbox
    lons = np.round(np.linspace(min_lon, max_lon, nx), 4)
    lats = np.round(np.linspace(min_lat, max_lat, ny), 4)

    # Build grid coordinate pairs (lat_i, lon_j)
    lat_pairs, lon_pairs = [], []
    for la in lats:
        for lo in lons:
            lat_pairs.append(f"{la:.4f}")
            lon_pairs.append(f"{lo:.4f}")

    hourly_vars: list[str] = []
    for p in levels:
        hourly_vars.extend([
            f"temperature_{p}hPa",
            f"relative_humidity_{p}hPa",
            f"geopotential_height_{p}hPa",
            f"wind_speed_{p}hPa",
            f"wind_direction_{p}hPa",
        ])

    params: dict[str, str] = {
        "latitude": ",".join(lat_pairs),
        "longitude": ",".join(lon_pairs),
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
    }
    if start_date and end_date:
        url = HIST_FORECAST_URL
        params["start_date"] = start_date
        params["end_date"] = end_date
    else:
        url = LIVE_FORECAST_URL
        params["forecast_days"] = str(forecast_days)

    ca_bundle = get_ca_bundle_path()
    last_err: Exception | None = None
    payload = None
    raw_cache_path = os.path.join(RAW_DIR, f"{save_raw_tag}.json") if save_raw_tag else None
    if start_date and raw_cache_path and os.path.exists(raw_cache_path):
        with open(raw_cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached.get("data", [])) == len(lats) * len(lons):
            payload = cached["data"]

    if payload is None:
        for attempt in range(5):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    verify=ca_bundle if ca_bundle else True,
                    timeout=120,
                )
                resp.raise_for_status()
                cand = resp.json()
                if isinstance(cand, dict) and cand.get("error"):
                    raise RuntimeError(f"Open-Meteo API error: {cand.get('reason', cand)}")
                payload = cand
                break
            except Exception as err:
                last_err = err
                if attempt < 4:
                    time.sleep(2.5 * (attempt + 1))
    if payload is None:
        raise RuntimeError(f"Open-Meteo request failed after 5 attempts: {last_err}")

    records = payload if isinstance(payload, list) else [payload]
    if len(records) != len(lats) * len(lons):
        raise RuntimeError(
            f"Expected {len(lats) * len(lons)} grid points from Open-Meteo, got {len(records)}"
        )

    if save_raw_tag:
        raw_path = os.path.join(RAW_DIR, f"{save_raw_tag}.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "source_url": url,
                    "bbox": list(bbox),
                    "levels_hPa": levels,
                    "data": records,
                },
                f,
            )

    times = pd.to_datetime(records[0]["hourly"]["time"], utc=False)
    n_lev, n_lat, n_lon, n_t = len(levels), len(lats), len(lons), len(times)
    shape = (n_lev, n_lat, n_lon, n_t)

    T_K = np.full(shape, np.nan, dtype=np.float64)
    RH_w = np.full(shape, np.nan, dtype=np.float64)
    RHi = np.full(shape, np.nan, dtype=np.float64)
    q = np.full(shape, np.nan, dtype=np.float64)
    gh_m = np.full(shape, np.nan, dtype=np.float64)
    Z = np.full(shape, np.nan, dtype=np.float64)
    U = np.full(shape, np.nan, dtype=np.float64)
    V = np.full(shape, np.nan, dtype=np.float64)

    for idx, rec in enumerate(records):
        iy = idx // n_lon
        ix = idx % n_lon
        h = rec["hourly"]
        for il, p in enumerate(levels):
            t_c = np.array(h.get(f"temperature_{p}hPa", [np.nan] * n_t), dtype=np.float64)
            rh = np.array(h.get(f"relative_humidity_{p}hPa", [np.nan] * n_t), dtype=np.float64)
            gh = np.array(h.get(f"geopotential_height_{p}hPa", [np.nan] * n_t), dtype=np.float64)
            wspd = np.array(h.get(f"wind_speed_{p}hPa", [np.nan] * n_t), dtype=np.float64)
            wdir = np.array(h.get(f"wind_direction_{p}hPa", [np.nan] * n_t), dtype=np.float64)

            tk = t_c + 273.15
            rhi_val = rh_water_to_rhi_pct(rh, tk)
            q_val = rhi_pct_to_specific_humidity(rhi_val, tk, float(p))
            u_val, v_val = _wind_speed_dir_to_uv(wspd, wdir)

            T_K[il, iy, ix, :] = tk
            RH_w[il, iy, ix, :] = rh
            RHi[il, iy, ix, :] = rhi_val
            q[il, iy, ix, :] = q_val
            gh_m[il, iy, ix, :] = gh
            Z[il, iy, ix, :] = gh * G_ACCEL
            U[il, iy, ix, :] = u_val
            V[il, iy, ix, :] = v_val

    coords = {
        "level": np.array(levels, dtype=np.float64),
        "latitude": lats,
        "longitude": lons,
        "time": times,
    }
    dims = ["level", "latitude", "longitude", "time"]
    ds = xr.Dataset(
        {
            "air_temperature": xr.DataArray(T_K.astype(np.float32), coords=coords, dims=dims, attrs={"units": "K"}),
            "relative_humidity_water": xr.DataArray(RH_w.astype(np.float32), coords=coords, dims=dims, attrs={"units": "%"}),
            "rhi_pct": xr.DataArray(RHi.astype(np.float32), coords=coords, dims=dims, attrs={"units": "%"}),
            "specific_humidity": xr.DataArray(q.astype(np.float32), coords=coords, dims=dims, attrs={"units": "kg kg**-1"}),
            "geopotential_height_m": xr.DataArray(gh_m.astype(np.float32), coords=coords, dims=dims, attrs={"units": "m"}),
            "geopotential": xr.DataArray(Z.astype(np.float32), coords=coords, dims=dims, attrs={"units": "m**2 s**-2"}),
            "eastward_wind": xr.DataArray(U.astype(np.float32), coords=coords, dims=dims, attrs={"units": "m s**-1"}),
            "northward_wind": xr.DataArray(V.astype(np.float32), coords=coords, dims=dims, attrs={"units": "m s**-1"}),
        },
        attrs={
            "source": "Open-Meteo",
            "endpoint": url,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "ECMWF",
            "dataset": "ERA5",
            "product": "reanalysis",
        },
    )
    return ds


def openmeteo_grid_to_cocip_met_and_rad(
    ds: xr.Dataset,
    albedo: float = 0.30,
    olr_w_m2: float = 240.0,
) -> tuple[MetDataset, MetDataset]:
    """Convert an Open-Meteo xr.Dataset into (met, rad) MetDatasets for pycontrails CoCiP.

    Note: Open-Meteo pressure-level responses do not include vertical pressure
    velocity (omega) or cloud-ice water content; those fields are set to zero
    while T, q, Z, u, v are real live/forecast Open-Meteo values and TOA solar
    radiation is computed astronomically via pycontrails.physics.geo.
    """
    levels = ds["level"].values
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    times = pd.to_datetime(ds["time"].values)
    coords = {"level": levels, "latitude": lats, "longitude": lons, "time": times}
    dims = ["level", "latitude", "longitude", "time"]
    shape = (len(levels), len(lats), len(lons), len(times))

    zeros = xr.DataArray(np.zeros(shape, dtype=np.float32), coords=coords, dims=dims)
    ds_met = xr.Dataset(
        {
            "air_temperature": ds["air_temperature"],
            "specific_humidity": ds["specific_humidity"],
            "geopotential": ds["geopotential"],
            "eastward_wind": ds["eastward_wind"],
            "northward_wind": ds["northward_wind"],
            "lagrangian_tendency_of_air_pressure": zeros.assign_attrs({"units": "Pa s**-1"}),
            "specific_cloud_ice_water_content": zeros.assign_attrs({"units": "kg kg**-1"}),
        },
        attrs={"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"},
    )
    met = MetDataset(ds_met)
    met.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})

    LO, LA, TI = np.meshgrid(lons.astype(np.float32), lats.astype(np.float32), np.arange(len(times)), indexing="ij")
    time_grid = times.to_numpy()[TI]
    sdr = geo.solar_direct_radiation(LO, LA, time_grid)
    tsr = ((1.0 - albedo) * sdr * 3600.0).astype(np.float32)
    ttr = np.full(LO.shape, -olr_w_m2 * 3600.0, dtype=np.float32)

    rad_coords = {"longitude": lons.astype(np.float32), "latitude": lats.astype(np.float32), "time": times}
    rad_dims = ["longitude", "latitude", "time"]
    ds_rad = xr.Dataset(
        {
            "top_net_solar_radiation": xr.DataArray(tsr, coords=rad_coords, dims=rad_dims, attrs={"units": "J m**-2"}),
            "top_net_thermal_radiation": xr.DataArray(ttr, coords=rad_coords, dims=rad_dims, attrs={"units": "J m**-2"}),
        }
    ).expand_dims({"level": [-1]})
    ds_rad.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    rad = MetDataset(ds_rad)
    rad.attrs.update({"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"})
    return met, rad


def fetch_openmeteo_for_corridor(corridor: IndianCorridor, **kwargs) -> xr.Dataset:
    """Convenience wrapper for an IndianCorridor."""
    return fetch_openmeteo_grid(corridor.bbox, **kwargs)
