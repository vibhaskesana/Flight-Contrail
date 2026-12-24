"""
FastAPI backend — full product layer.

Endpoints:
  GET  /health                           -> liveness check
  GET  /corridors                        -> list configured corridors
  GET  /flight/{flight_id}/climate-score -> live OpenSky + live Open-Meteo (350-150 hPa) + CO2 + CoCiP
  POST /estimate                         -> trajectory JSON -> CO2 + CoCiP contrail score
  GET  /route-advisory/{corridor_name}   -> FL290-FL430 altitude band recommendation
"""
from __future__ import annotations

import math
import os
import sys
from typing import List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import CORRIDORS
from data.openmeteo_client import (
    fetch_openmeteo_for_corridor,
    openmeteo_grid_to_cocip_met_and_rad,
)
from data.opensky_client import clean_aircraft_states, fetch_live_states_over_corridor
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.data_matching import match_flights_to_weather_grid
from physics.met_builder import build_synthetic_met, build_synthetic_rad
from physics.route_advisor import _inject_cocip_aircraft_vars, advise_route

app = FastAPI(
    title="Indian Airspace Contrail Climate Impact API",
    description="Per-flight CO2 and contrail scoring for Indian domestic corridors (with live 350-150 hPa weather).",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────
class WaypointIn(BaseModel):
    longitude: float
    latitude: float
    altitude_ft: float
    time: str  # ISO 8601 e.g. "2026-12-23T06:00:00"


class EstimateRequest(BaseModel):
    flight_id: str
    aircraft_type: str = "A320"
    waypoints: List[WaypointIn]
    use_live_weather: bool = True


class ClimateScore(BaseModel):
    flight_id: str
    aircraft_type: str
    co2_kg: float
    contrail_formed: bool
    contrail_waypoints: int
    contrail_ef_J: float
    weather_source: str = "Open-Meteo Live (350-150 hPa)"
    matched_T_C: Optional[float] = None
    matched_RHi_pct: Optional[float] = None
    sac_satisfied: Optional[bool] = None
    issr_satisfied: Optional[bool] = None
    note: str


class AltitudeBand(BaseModel):
    band_name: str
    altitude_ft: int
    co2_kg: float
    contrail_ef: float
    contrail_waypoints: int
    recommendation: str
    weather_source: str = "Open-Meteo Live (350-150 hPa)"
    status: str = "ok"


# ── Helpers ────────────────────────────────────────────────────────────────
def _safe_float(v) -> float:
    try:
        f = float(v)
        return 0.0 if math.isnan(f) or math.isinf(f) else f
    except Exception:
        return 0.0


def _run_cocip_on_flight(fl, corridor_name: str, aircraft_type: str = "A320", use_live: bool = True):
    """Run CoCiP with live Open-Meteo (350-150 hPa) or synthetic fallback."""
    corridor = next((c for c in CORRIDORS if c.name == corridor_name), CORRIDORS[0])
    met = rad = None
    weather_source = "Synthetic ISA (Fallback)"
    ds_om = None

    if use_live:
        try:
            ds_om = fetch_openmeteo_for_corridor(corridor, nx=5, ny=5, forecast_days=2)
            met, rad = openmeteo_grid_to_cocip_met_and_rad(ds_om)
            weather_source = "Open-Meteo Live (350-150 hPa)"
        except Exception:
            ds_om = None

    if met is None or rad is None:
        today = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
        met = build_synthetic_met(corridor.bbox, f"{today} 00:00:00", f"{today} 23:00:00")
        rad = build_synthetic_rad(corridor.bbox, f"{today} 00:00:00", f"{today} 23:00:00")

    from pycontrails.models.cocip import Cocip
    from pycontrails.models.humidity_scaling import ConstantHumidityScaling

    fl_r = fl.resample_and_fill(freq="1min", drop=False) if len(fl.dataframe) > 1 else fl
    fl_r = _inject_cocip_aircraft_vars(fl_r, aircraft_type)
    model = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling(rhi_adj=0.97))
    output = model.eval(source=fl_r)
    return output.dataframe, weather_source, ds_om


# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "version": "2.1.0"}


@app.get("/corridors")
def list_corridors():
    return [
        {"name": c.name, "origin": c.origin_icao, "dest": c.dest_icao, "bbox": c.bbox}
        for c in CORRIDORS
    ]


@app.get("/flight/{flight_id}/climate-score", response_model=ClimateScore)
def climate_score(flight_id: str, corridor_name: str = "Delhi-Mumbai", use_live_weather: bool = True):
    """Look up a live flight from OpenSky and score it against live 350-150 hPa weather."""
    corridor = next((c for c in CORRIDORS if c.name == corridor_name), None)
    if corridor is None:
        raise HTTPException(404, f"Unknown corridor '{corridor_name}'")

    live_raw = fetch_live_states_over_corridor(corridor)
    live = clean_aircraft_states(live_raw)
    if live.empty:
        raise HTTPException(503, "OpenSky returned no valid aircraft. Try again in a moment.")

    match = live[live["callsign"] == flight_id.strip()] if "callsign" in live.columns else pd.DataFrame()
    if match.empty:
        raise HTTPException(404, f"'{flight_id}' not currently visible in {corridor_name}.")

    row = match.iloc[0]
    alt_m = _safe_float(row["altitude_m"])
    alt_ft = alt_m / 0.3048
    lat = _safe_float(row["latitude"])
    lon = _safe_float(row["longitude"])
    vel = _safe_float(row.get("velocity_m_s", 230.0)) or 230.0

    # Project a short 4-waypoint segment along current heading/track for CoCiP
    n = 4
    t0 = pd.Timestamp.utcnow().tz_localize(None).floor("min")
    traj = pd.DataFrame(
        {
            "longitude": np.linspace(lon, min(lon + 0.3, corridor.bbox[2]), n),
            "latitude": np.linspace(lat, min(lat + 0.3, corridor.bbox[3]), n),
            "altitude": [alt_m] * n,
            "true_airspeed": [vel] * n,
            "time": pd.date_range(t0, periods=n, freq="3min"),
        }
    )
    fl = build_flight_from_trajectory(traj, flight_id)
    fl = estimate_fuel_and_co2(fl, aircraft_type="A320")
    co2 = _safe_float(fl["co2_kg"].sum())

    matched_t_c = matched_rhi = None
    sac_sat = issr_sat = None
    weather_source = "Synthetic ISA (Fallback)"

    try:
        out_df, weather_source, ds_om = _run_cocip_on_flight(fl, corridor_name, "A320", use_live=use_live_weather)
        ef = _safe_float(np.nansum(out_df["ef"].values)) if "ef" in out_df.columns else 0.0
        n_c = int((out_df["sac"] > 0).sum()) if "sac" in out_df.columns else 0
        if ds_om is not None:
            m_df = match_flights_to_weather_grid(match.iloc[[0]], ds_om)
            if bool(m_df.loc[0, "in_weather_domain"]):
                matched_t_c = float(m_df.loc[0, "matched_T_C"])
                matched_rhi = float(m_df.loc[0, "matched_RHi_pct"])
                sac_sat = bool(m_df.loc[0, "sac_satisfied"])
                issr_sat = bool(m_df.loc[0, "issr_satisfied"])
        formed = bool(sac_sat) if sac_sat is not None else (n_c > 0)
    except Exception:
        ef = 0.0
        n_c = 0
        formed = False

    return ClimateScore(
        flight_id=flight_id,
        aircraft_type="A320",
        co2_kg=round(co2, 2),
        contrail_formed=formed,
        contrail_waypoints=n_c,
        contrail_ef_J=round(ef, 2),
        weather_source=weather_source,
        matched_T_C=matched_t_c,
        matched_RHi_pct=matched_rhi,
        sac_satisfied=sac_sat,
        issr_satisfied=issr_sat,
        note=f"Alt {alt_ft:,.0f} ft | {weather_source} | {'SAC satisfied' if formed else 'No SAC formation'}.",
    )


@app.post("/estimate", response_model=ClimateScore)
def estimate(req: EstimateRequest):
    """Accept a trajectory as JSON and return CO2 + CoCiP contrail score."""
    if len(req.waypoints) < 2:
        raise HTTPException(400, "At least 2 waypoints required.")

    df = pd.DataFrame([w.model_dump() for w in req.waypoints])
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_localize(None)

    fl = build_flight_from_trajectory(df, req.flight_id, req.aircraft_type)
    fl = estimate_fuel_and_co2(fl, aircraft_type=req.aircraft_type)
    co2 = _safe_float(fl["co2_kg"].sum())

    avg_lat = df["latitude"].mean()
    avg_lon = df["longitude"].mean()
    corridor = min(
        CORRIDORS,
        key=lambda c: abs((c.bbox[1] + c.bbox[3]) / 2 - avg_lat) + abs((c.bbox[0] + c.bbox[2]) / 2 - avg_lon),
    )

    matched_t_c = matched_rhi = None
    sac_sat = issr_sat = None
    weather_source = "Synthetic ISA (Fallback)"

    try:
        out_df, weather_source, ds_om = _run_cocip_on_flight(
            fl, corridor.name, req.aircraft_type, use_live=req.use_live_weather
        )
        ef = _safe_float(np.nansum(out_df["ef"].values)) if "ef" in out_df.columns else 0.0
        n_c = int((out_df["sac"] > 0).sum()) if "sac" in out_df.columns else 0
        if ds_om is not None:
            m_df = match_flights_to_weather_grid(df, ds_om)
            valid_m = m_df[m_df["in_weather_domain"] == True]
            if not valid_m.empty:
                matched_t_c = round(float(valid_m["matched_T_C"].mean()), 2)
                matched_rhi = round(float(valid_m["matched_RHi_pct"].mean()), 2)
                sac_sat = bool(valid_m["sac_satisfied"].any())
                issr_sat = bool(valid_m["issr_satisfied"].any())
        formed = n_c > 0 or bool(sac_sat)
    except Exception:
        ef = 0.0
        n_c = 0
        formed = False

    return ClimateScore(
        flight_id=req.flight_id,
        aircraft_type=req.aircraft_type,
        co2_kg=round(co2, 2),
        contrail_formed=formed,
        contrail_waypoints=n_c,
        contrail_ef_J=round(ef, 2),
        weather_source=weather_source,
        matched_T_C=matched_t_c,
        matched_RHi_pct=matched_rhi,
        sac_satisfied=sac_sat,
        issr_satisfied=issr_sat,
        note=f"CoCiP run on {corridor.name} ({weather_source}). {n_c} contrail waypoints.",
    )


@app.get("/route-advisory/{corridor_name}", response_model=List[AltitudeBand])
def route_advisory(
    corridor_name: str,
    date: str | None = None,
    aircraft_type: str = "A320",
    use_live_weather: bool = True,
):
    """Return FL290-FL430 altitude band recommendations ranked by contrail impact."""
    corridor = next((c for c in CORRIDORS if c.name == corridor_name), None)
    if corridor is None:
        raise HTTPException(404, f"Unknown corridor '{corridor_name}'")

    advice = advise_route(
        corridor,
        date_str=date,
        aircraft_type=aircraft_type,
        use_live_weather=use_live_weather,
    )
    return [AltitudeBand(**r) for r in advice]
