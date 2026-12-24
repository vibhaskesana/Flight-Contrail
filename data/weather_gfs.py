"""
NOAA GFS forecast fetcher - free, no auth, served from AWS Open Data.

ERA5 (weather_era5.py) is reanalysis: it tells you what the atmosphere
*actually did*, available only after the fact. GFS forecast is what lets the
system be genuinely forward-looking (Phase 4/5 of the plan) - scoring a
flight's contrail risk *before* it departs, using forecast humidity instead
of after-the-fact reanalysis.

Uses `herbie-data`, which wraps the public NOAA S3 buckets - no account,
no key.
"""
from __future__ import annotations

import os
from herbie import Herbie

from config import CORRIDORS, PRESSURE_LEVELS_HPA, DATA_DIR, IndianCorridor


def fetch_gfs_forecast_for_corridor(
    corridor: IndianCorridor,
    run_date: str,   # "YYYY-MM-DD"
    run_hour: int,    # 0, 6, 12, 18 (GFS cycle)
    lead_hours: int,  # forecast lead time, e.g. 12 for a 12h-ahead forecast
) -> str:
    """Download a GFS pressure-level forecast slice for a corridor.

    Returns the local grib2 file path, subset to the corridor bbox.
    """
    h = Herbie(
        f"{run_date} {run_hour:02d}:00",
        model="gfs",
        product="pgrb2.0p25",
        fxx=lead_hours,
    )

    # Humidity + temperature + wind on pressure levels near cruise altitude
    search_str = "|".join(
        [f":{lvl} mb:" for lvl in PRESSURE_LEVELS_HPA]
    )
    ds = h.xarray(search_str)

    min_lon, min_lat, max_lon, max_lat = corridor.bbox
    ds_sub = ds.sel(
        latitude=slice(max_lat, min_lat),
        longitude=slice(min_lon % 360, max_lon % 360),
    )

    out_path = os.path.join(
        DATA_DIR,
        f"gfs_{corridor.name.replace(' ', '_')}_{run_date}_{run_hour:02d}z_f{lead_hours:03d}.nc",
    )
    ds_sub.to_netcdf(out_path)
    return out_path


if __name__ == "__main__":
    corridor = CORRIDORS[0]
    path = fetch_gfs_forecast_for_corridor(corridor, "2026-01-15", 0, 12)
    print(f"Saved GFS forecast slice to {path}")
