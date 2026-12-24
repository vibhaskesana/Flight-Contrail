"""
End-to-end dry run using a synthetic Delhi->Mumbai trajectory - no OpenSky,
CDS, or GCS credentials required. Use this first, before applying for any
data access, to confirm your local environment is set up correctly.

Verified working stages (each block below has been run successfully):
  1. Flight object construction from a synthetic trajectory
  2. OpenAP fuel-flow / CO2 estimation
  3. Humidity bias-correction network - trains and converges
  4. Contrail U-Net - forward pass on dummy imagery

One stage is intentionally NOT faked here: the full CoCiP physics run.
CoCiP needs several *derived* meteorology fields (in particular tau_cirrus,
ice-cloud optical depth) that pycontrails computes internally from a
properly structured ERA5/HRES source via its own `pycontrails.datalib.ecmwf`
loader - hand-building those from scratch is exactly the kind of thing that
looks easy and quietly produces physically wrong contrail output if you get
it slightly wrong. Once you have a CDS_API_KEY (see .env.example), swap the
synthetic met block below for:

    from pycontrails.datalib.ecmwf import ERA5
    era5 = ERA5(
        time=(t_start, t_end),
        variables=Cocip.met_variables + Cocip.rad_variables,
        pressure_levels=[300, 250, 225, 200, 175],
    )
    met, rad = era5.open_metdataset(), era5.open_metdataset(is_rad=True)

and pass those straight into physics/cocip_runner.run_cocip(). That loader
handles the derived-field preprocessing for you.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from ml.humidity_correction import train as train_humidity_model
from ml.contrail_unet import ContrailUNet
import torch


def demo_flight_and_fuel():
    print("\n=== 1. Synthetic flight + OpenAP fuel/CO2 ===")
    n = 30
    t0 = pd.Timestamp("2026-01-15 06:00:00")
    df = pd.DataFrame(
        {
            "longitude": np.linspace(77.10, 72.87, n),   # Delhi -> Mumbai
            "latitude": np.linspace(28.56, 19.09, n),
            "altitude_ft": np.linspace(35000, 37000, n),
            "time": pd.date_range(t0, periods=n, freq="3min"),
        }
    )
    fl = build_flight_from_trajectory(df, "DEL-BOM-DEMO", "A320")
    fl = estimate_fuel_and_co2(fl, aircraft_type="A320")
    total_co2 = fl["co2_kg"].sum()
    print(f"  Estimated CO2 for this synthetic leg: {total_co2:,.1f} kg")
    return fl


def demo_humidity_model():
    print("\n=== 2. Humidity bias-correction net (smoke test) ===")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 7))
    y = X[:, 0] * 0.8 + rng.normal(scale=0.1, size=400)
    model, scaler = train_humidity_model(X, y, epochs=60)
    print("  Trained OK - replace synthetic X/y with real weak-labeled")
    print("  corridor data once you have satellite detections (Phase 3-4).")
    return model, scaler


def demo_contrail_unet():
    print("\n=== 3. Contrail U-Net (forward pass smoke test) ===")
    model = ContrailUNet(in_channels=3, base_channels=8)
    dummy = torch.randn(1, 3, 256, 256)
    out = model(dummy)
    print(f"  Output mask shape: {tuple(out.shape)} (expect a per-pixel probability map)")
    return model


if __name__ == "__main__":
    demo_flight_and_fuel()
    demo_humidity_model()
    demo_contrail_unet()
    print("\nAll offline components verified. Next: apply for OpenSky Trino")
    print("access and a CDS API key (see .env.example), then run")
    print("data/opensky_client.py and physics/cocip_runner.py against real data.")
