"""
Runs the CoCiP (Contrail Cirrus Prediction) physics model from `pycontrails`
on a flight trajectory + weather fields, and computes fuel/CO2 burn with
OpenAP.

This module is deliberately the "baseline" layer - it reproduces the
published methodology (Schmidt-Appleman formation criterion + persistence +
radiative forcing). The project's novelty sits in ml/, which corrects the
humidity field this runner consumes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from pycontrails import Flight, MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from openap import FuelFlow


def build_flight_from_trajectory(
    df: pd.DataFrame, flight_id: str, aircraft_type: str = "A320"
) -> Flight:
    """df must have columns: longitude, latitude, altitude (m or ft via
    altitude_ft), time."""
    alt_col = "altitude_ft" if "altitude_ft" in df.columns else "altitude"
    return Flight(
        longitude=df["longitude"].to_numpy(),
        latitude=df["latitude"].to_numpy(),
        **{alt_col: df[alt_col].to_numpy()},
        time=pd.to_datetime(df["time"]),
        attrs={"flight_id": flight_id, "aircraft_type": aircraft_type},
    )


def estimate_fuel_and_co2(flight: Flight, aircraft_type: str) -> Flight:
    """Attach fuel flow / CO2 estimates using OpenAP (open-source aircraft
    performance model - same library used in the published TOP trajectory
    optimizer research)."""
    fuelflow = FuelFlow(ac=aircraft_type)
    df = flight.dataframe
    tas = df.get("true_airspeed", pd.Series(np.full(len(df), 230.0)))  # m/s fallback
    alt_m = df["altitude"] if "altitude" in df.columns else df["altitude_ft"] * 0.3048

    ff = np.atleast_1d(fuelflow.enroute(
        mass=aircraft_type_typical_mass(aircraft_type),
        tas=tas.to_numpy(),
        alt=alt_m.to_numpy(),
        vs=np.zeros(len(df)),
    ))
    flight["fuel_flow_kg_s"] = ff
    # CO2 factor: ~3.16 kg CO2 per kg jet fuel burned
    
    # Ensure dt_s is properly handled for single-row snapshots
    if len(df) <= 1:
        # Assume a typical 1.5 hour (5400s) flight duration for a snapshot to provide a realistic total trip estimate
        dt_s = np.array([5400.0])
    else:
        dt_s = np.gradient(df["time"].astype("int64").to_numpy() / 1e9)
        
    flight["co2_kg"] = ff * dt_s * 3.16
    return flight


def aircraft_type_typical_mass(aircraft_type: str) -> float:
    # Rough cruise mass fallback (kg) by common narrow/wide-body class.
    defaults = {"A320": 66000, "A321": 78000, "B737": 65000, "B738": 70000, "B77W": 280000}
    return defaults.get(aircraft_type, 68000)


def run_cocip(
    flight: Flight,
    met: MetDataset,
    rad: MetDataset,
    humidity_scaling=None,
) -> pd.DataFrame:
    """Run the CoCiP model and return the per-waypoint contrail output,
    including estimated radiative forcing where a contrail formed.

    `humidity_scaling` defaults to pycontrails' built-in constant scaling;
    pass an instance of ml.humidity_correction.LearnedHumidityScaling to use
    the project's own bias-corrected humidity field instead (see ml/).
    """
    model = Cocip(
        met=met,
        rad=rad,
        humidity_scaling=humidity_scaling or ConstantHumidityScaling(),
    )
    output = model.eval(source=flight)
    return output.dataframe


if __name__ == "__main__":
    # Minimal sanity check with a synthetic Delhi -> Mumbai trajectory.
    # (No real ERA5/GFS wired in here - see scripts/run_demo.py for the
    # fully synthetic end-to-end dry run that doesn't need any network
    # access at all.)
    n = 50
    t0 = pd.Timestamp("2026-01-15 06:00:00")
    df = pd.DataFrame(
        {
            "longitude": np.linspace(77.10, 72.87, n),
            "latitude": np.linspace(28.56, 19.09, n),
            "altitude_ft": np.linspace(35000, 37000, n),
            "time": pd.date_range(t0, periods=n, freq="2min"),
        }
    )
    fl = build_flight_from_trajectory(df, "DEL-BOM-TEST", "A320")
    print(fl.dataframe.head())
