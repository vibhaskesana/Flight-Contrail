"""
ERA5 reanalysis fetcher (Copernicus Climate Data Store - free, registration
only, no payment). Used to drive CoCiP for *historical* flights, and as the
training target when validating the humidity bias-correction model.

Pulls the specific variables pycontrails' CoCiP needs on pressure levels:
temperature, specific humidity, geopotential, u/v wind.
"""
from __future__ import annotations

import os
import cdsapi

from config import CDS, CORRIDORS, PRESSURE_LEVELS_HPA, DATA_DIR, IndianCorridor


ERA5_VARIABLES = [
    "temperature",
    "specific_humidity",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
]


def fetch_era5_for_corridor(
    corridor: IndianCorridor,
    date: str,          # "YYYY-MM-DD"
    time_hours: list[str],  # e.g. ["00:00", "06:00", "12:00", "18:00"]
) -> str:
    """Download an ERA5 pressure-level slice covering a corridor + day.

    Returns the local NetCDF file path. One call per corridor per day keeps
    each request small - stay inside CDS's fair-use queue rather than
    requesting months of data in one shot.
    """
    if not CDS["key"]:
        raise RuntimeError(
            "CDS_API_KEY not set. Register at https://cds.climate.copernicus.eu "
            "and copy your key from https://cds.climate.copernicus.eu/how-to-api"
        )

    client = cdsapi.Client(url=CDS["url"], key=CDS["key"])
    min_lon, min_lat, max_lon, max_lat = corridor.bbox
    # CDS area format is [north, west, south, east]
    area = [max_lat, min_lon, min_lat, max_lon]

    out_path = os.path.join(
        DATA_DIR, f"era5_{corridor.name.replace(' ', '_')}_{date}.nc"
    )

    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": "reanalysis",
            "format": "netcdf",
            "variable": ERA5_VARIABLES,
            "pressure_level": [str(p) for p in PRESSURE_LEVELS_HPA],
            "year": date.split("-")[0],
            "month": date.split("-")[1],
            "day": date.split("-")[2],
            "time": time_hours,
            "area": area,
        },
        out_path,
    )
    return out_path


if __name__ == "__main__":
    corridor = CORRIDORS[0]
    path = fetch_era5_for_corridor(corridor, "2026-01-15", ["00:00", "06:00", "12:00", "18:00"])
    print(f"Saved ERA5 slice to {path}")
