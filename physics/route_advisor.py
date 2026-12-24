"""
physics/route_advisor.py
========================
Evaluates candidate cruise flight levels (FL290–FL430) for a corridor and
ranks them by contrail Energy Forcing (EF) while reporting fuel burn & CO2
trade-offs.

Uses real live Open-Meteo 4D upper-air weather (350–150 hPa, up to ~46,000 ft)
by default, with explicit offline fallback to synthetic ISA meteorology only
when `use_live_weather=False` or network/API is unavailable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling

from config import CORRIDORS, IndianCorridor
from data.openmeteo_client import (
    fetch_openmeteo_for_corridor,
    openmeteo_grid_to_cocip_met_and_rad,
)
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.met_builder import build_synthetic_met, build_synthetic_rad

ALTITUDE_BANDS = [
    ("FL290 (29 000 ft)", 29_000),
    ("FL330 (33 000 ft)", 33_000),
    ("FL350 (35 000 ft)", 35_000),
    ("FL370 (37 000 ft)", 37_000),
    ("FL390 (39 000 ft)", 39_000),
    ("FL410 (41 000 ft)", 41_000),
    ("FL430 (43 000 ft)", 43_000),
]


def _inject_cocip_aircraft_vars(fl, aircraft_type: str):
    specs = {
        "A320": (0.36, 0.74, 66000.0, 35.8, 1.0e15),
        "A321": (0.36, 0.89, 78000.0, 35.8, 1.0e15),
        "B737": (0.35, 0.70, 65000.0, 35.8, 1.0e15),
        "B738": (0.35, 0.74, 70000.0, 35.8, 1.0e15),
        "B77W": (0.38, 1.85, 280000.0, 64.8, 1.0e15),
    }
    eta, ff, mass, span, nvpm = specs.get(aircraft_type, (0.36, 0.74, 68000.0, 35.8, 1.0e15))
    n = len(fl.dataframe)
    fl["engine_efficiency"] = np.full(n, eta)
    fl["fuel_flow"] = np.full(n, ff)
    fl["fuel_flow_per_engine"] = np.full(n, ff / 2.0)
    fl["aircraft_mass"] = np.full(n, mass)
    fl["wingspan"] = np.full(n, span)
    fl["nvpm_ei_n"] = np.full(n, nvpm)
    return fl


def advise_route(
    corridor: IndianCorridor,
    date_str: str | None = None,
    aircraft_type: str = "A320",
    n_waypoints: int = 25,
    use_live_weather: bool = True,
    rhi_adj: float = 0.97,
    bands: list[tuple[str, int]] | None = None,
) -> list[dict]:
    """Evaluate candidate cruise altitude bands and rank by ascending contrail EF."""
    weather_source = "Synthetic ISA (Fallback)"
    met = None
    rad = None
    t0: pd.Timestamp

    if use_live_weather:
        try:
            ds_om = fetch_openmeteo_for_corridor(corridor, nx=5, ny=5, forecast_days=2)
            met, rad = openmeteo_grid_to_cocip_met_and_rad(ds_om)
            t0 = pd.Timestamp.utcnow().tz_localize(None).floor("min")
            weather_source = "Open-Meteo Live (350–150 hPa)"
        except Exception as e:
            print(f"[route_advisor] Live Open-Meteo fetch failed ({e}), falling back to synthetic ISA.")

    if met is None or rad is None:
        use_date = date_str or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
        t_start = f"{use_date} 00:00:00"
        t_end = f"{use_date} 18:00:00"
        met = build_synthetic_met(corridor.bbox, t_start, t_end)
        rad = build_synthetic_rad(corridor.bbox, t_start, t_end)
        t0 = pd.Timestamp(f"{use_date} 06:00:00")

    min_lon, min_lat, max_lon, max_lat = corridor.bbox
    target_bands = bands or ALTITUDE_BANDS

    results = []
    for band_name, alt_ft in target_bands:
        df = pd.DataFrame(
            {
                "longitude": np.linspace(min_lon + 0.5, max_lon - 0.5, n_waypoints),
                "latitude": np.linspace(min_lat + 0.5, max_lat - 0.5, n_waypoints),
                "altitude_ft": np.full(n_waypoints, float(alt_ft)),
                "time": pd.date_range(t0, periods=n_waypoints, freq="2min"),
            }
        )
        fl = build_flight_from_trajectory(
            df, f"{corridor.origin_icao}-{corridor.dest_icao}-ADV", aircraft_type
        )
        fl = estimate_fuel_and_co2(fl, aircraft_type)
        co2 = float(fl["co2_kg"].sum())

        fl_r = fl.resample_and_fill(freq="1min", drop=False)
        fl_r = _inject_cocip_aircraft_vars(fl_r, aircraft_type)

        try:
            model = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling(rhi_adj=rhi_adj))
            out = model.eval(source=fl_r).dataframe
            ef_total = float(np.nansum(out["ef"].values)) if "ef" in out.columns else 0.0
            n_contrail = int((out["sac"] > 0).sum()) if "sac" in out.columns else 0
            status = "ok"
        except Exception as exc:
            ef_total, n_contrail = 0.0, 0
            status = f"error: {exc}"

        results.append(
            {
                "band_name": band_name,
                "altitude_ft": alt_ft,
                "co2_kg": round(co2, 1),
                "contrail_ef": round(ef_total, 2),
                "contrail_waypoints": n_contrail,
                "weather_source": weather_source,
                "status": status,
            }
        )

    results.sort(key=lambda r: (r["contrail_ef"], r["co2_kg"]))
    for i, r in enumerate(results):
        if i == 0:
            r["recommendation"] = "✅ Recommended"
        elif r["contrail_ef"] <= 0:
            r["recommendation"] = "🟢 Low/Cooling"
        elif i < len(results) - 1:
            r["recommendation"] = "🟡 Acceptable"
        else:
            r["recommendation"] = "⚠️ Avoid"

    return results
