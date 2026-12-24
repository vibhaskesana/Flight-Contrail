import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import pandas as pd
import streamlit as st
import torch

from config import CORRIDORS
from data.openmeteo_client import (
    fetch_openmeteo_for_corridor,
    openmeteo_grid_to_cocip_met_and_rad,
)
from data.opensky_client import clean_aircraft_states, fetch_live_states_over_corridor
from ml.contrail_unet import ContrailUNet
from ml.humidity_correction import HumidityCorrectionNet
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.data_matching import match_flights_to_weather_grid
from physics.met_builder import build_synthetic_met, build_synthetic_rad
from physics.route_advisor import _inject_cocip_aircraft_vars, advise_route

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(BASE_DIR, "experiments")
FIG_DIR = os.path.join(EXP_DIR, "figures")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IndiaContrail",
    page_icon="✈️",
    layout="wide",
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("✈️ IndiaContrail")
st.sidebar.caption("Contrail climate-impact & avoidance research prototype for Indian airspace")

PAGES = [
    "🛰️ Live Contrail Checker",
    "📐 Flight CO₂ Estimator",
    "🔬 CoCiP Simulation",
    "🗺️ Route Advisory (FL290–FL430)",
    "📊 Research Validation & ML",
    "🤖 ML Playground",
    "📦 Dataset Browser",
]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.info(
    "Data sources:\n"
    "• OpenSky (live ADS-B)\n"
    "• Open-Meteo (live 350–150 hPa)\n"
    "• ERA5 & NOAA GFS (4D NWP)\n"
    "• OpenContrails (GCS)"
)

corridor_names = [c.name for c in CORRIDORS]

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LIVE CONTRAIL CHECKER (OpenSky + Live Open-Meteo 350-150 hPa)
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🛰️ Live Contrail Checker":
    st.title("🛰️ Live Contrail Checker (Real-Time Weather)")
    st.caption(
        "Fetches live aircraft from OpenSky and matches each flight's exact "
        "position, altitude (up to ~46,000 ft / 150 hPa), and timestamp against "
        "live Open-Meteo upper-air temperature and RHi (Murphy–Koop)."
    )

    corridor_name = st.selectbox("Select corridor", corridor_names)
    corridor = next(c for c in CORRIDORS if c.name == corridor_name)

    if st.button("🔍 Fetch Live Aircraft & Live Upper-Air Weather", use_container_width=True):
        with st.spinner("Querying OpenSky Network & Open-Meteo (350–150 hPa)…"):
            try:
                raw_df = fetch_live_states_over_corridor(corridor)
                clean_df = clean_aircraft_states(raw_df)
                if not clean_df.empty:
                    ds_om = fetch_openmeteo_for_corridor(corridor, nx=5, ny=5, forecast_days=2)
                    matched_df = match_flights_to_weather_grid(clean_df, ds_om)
                    st.session_state["live_matched_df"] = matched_df
                else:
                    st.session_state["live_matched_df"] = pd.DataFrame()
            except Exception as e:
                st.error(f"Live fetch failed: {e}")

    if "live_matched_df" in st.session_state:
        df: pd.DataFrame = st.session_state["live_matched_df"]
        if df.empty:
            st.warning("No airborne aircraft detected in this corridor right now. Try again shortly.")
        else:
            in_dom = df[df["in_weather_domain"] == True]
            n_sac = int(in_dom["sac_satisfied"].sum()) if not in_dom.empty else 0
            n_pers = int(in_dom["persistent_contrail"].sum()) if not in_dom.empty else 0
            n_40k = int((in_dom["altitude_ft"] >= 40000).sum()) if not in_dom.empty else 0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Airborne aircraft", len(df))
            c2.metric("Above 40,000 ft (matched)", n_40k)
            c3.metric("SAC satisfied", n_sac)
            c4.metric("Persistent (SAC + ISSR)", n_pers)

            st.markdown("---")
            st.subheader("Live positions")
            st.map(df[["latitude", "longitude"]].dropna())

            st.markdown("---")
            st.subheader("Matched Weather & Contrail Conditions")
            show_cols = [
                c
                for c in [
                    "callsign",
                    "altitude_ft",
                    "matched_pressure_hPa",
                    "matched_T_C",
                    "matched_RHi_pct",
                    "sac_satisfied",
                    "issr_satisfied",
                    "contrail_category",
                ]
                if c in df.columns
            ]
            st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FLIGHT CO2 ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📐 Flight CO₂ Estimator":
    st.title("📐 Flight CO₂ Estimator")
    st.caption("Enter origin/destination coordinates and aircraft type to estimate fuel burn and CO₂ via OpenAP.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Origin")
        o_lat = st.number_input("Latitude", value=28.56, format="%.4f", key="o_lat")
        o_lon = st.number_input("Longitude", value=77.10, format="%.4f", key="o_lon")
    with c2:
        st.subheader("Destination")
        d_lat = st.number_input("Latitude", value=19.09, format="%.4f", key="d_lat")
        d_lon = st.number_input("Longitude", value=72.87, format="%.4f", key="d_lon")

    ac_type = st.selectbox("Aircraft type", ["A320", "A321", "B737", "B738", "B77W"])
    alt_ft = st.slider("Cruise altitude (ft)", 28_000, 43_000, 35_000, 1_000)
    n_pts = st.slider("Trajectory waypoints", 10, 60, 30)

    if st.button("🚀 Calculate CO₂ & Contrail Physics", use_container_width=True):
        t0 = pd.Timestamp.utcnow().tz_localize(None).floor("min")
        df = pd.DataFrame(
            {
                "longitude": np.linspace(o_lon, d_lon, n_pts),
                "latitude": np.linspace(o_lat, d_lat, n_pts),
                "altitude_ft": np.full(n_pts, float(alt_ft)),
                "time": pd.date_range(t0, periods=n_pts, freq="3min"),
            }
        )
        fl = build_flight_from_trajectory(df, "CUSTOM-FLIGHT", ac_type)
        fl = estimate_fuel_and_co2(fl, aircraft_type=ac_type)
        co2 = float(fl["co2_kg"].sum())

        r1, r2 = st.columns(2)
        r1.metric("Estimated CO₂", f"{co2:,.0f} kg")
        r2.metric("Fuel Burn", f"{co2 / 3.16:,.0f} kg")

        st.map(df[["latitude", "longitude"]])
        chart_df = pd.DataFrame({"waypoint": range(n_pts), "fuel_flow_kg_s": fl["fuel_flow_kg_s"]})
        st.line_chart(chart_df.set_index("waypoint"), y="fuel_flow_kg_s")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. CoCiP SIMULATION (Live Open-Meteo or Synthetic Fallback)
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 CoCiP Simulation":
    st.title("🔬 CoCiP Contrail Physics Simulation")
    st.caption("Runs pycontrails CoCiP on a corridor trajectory using live Open-Meteo (350–150 hPa) or synthetic fallback.")

    corridor_name = st.selectbox("Corridor", corridor_names, key="cocip_corridor")
    corridor = next(c for c in CORRIDORS if c.name == corridor_name)
    alt_ft = st.slider("Cruise altitude (ft)", 29_000, 43_000, 41_000, 1_000, key="cocip_alt")
    ac_type = st.selectbox("Aircraft type", ["A320", "A321", "B737", "B738"], key="cocip_ac")
    use_live = st.checkbox("Use Live Open-Meteo 4D Weather (350–150 hPa)", value=True)

    if st.button("▶️ Run CoCiP Simulation", use_container_width=True):
        with st.spinner("Building MetDataset and running CoCiP…"):
            try:
                weather_src = "Synthetic ISA (Fallback)"
                if use_live:
                    ds_om = fetch_openmeteo_for_corridor(corridor, nx=5, ny=5, forecast_days=2)
                    met, rad = openmeteo_grid_to_cocip_met_and_rad(ds_om)
                    t0 = pd.Timestamp.utcnow().tz_localize(None).floor("min")
                    weather_src = "Open-Meteo Live (350–150 hPa)"
                else:
                    date_str = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
                    met = build_synthetic_met(corridor.bbox, f"{date_str} 00:00:00", f"{date_str} 18:00:00")
                    rad = build_synthetic_rad(corridor.bbox, f"{date_str} 00:00:00", f"{date_str} 18:00:00")
                    t0 = pd.Timestamp(f"{date_str} 06:00:00")

                n = 25
                min_lon, min_lat, max_lon, max_lat = corridor.bbox
                df = pd.DataFrame(
                    {
                        "longitude": np.linspace(min_lon + 0.5, max_lon - 0.5, n),
                        "latitude": np.linspace(min_lat + 0.5, max_lat - 0.5, n),
                        "altitude_ft": np.full(n, float(alt_ft)),
                        "time": pd.date_range(t0, periods=n, freq="3min"),
                    }
                )
                fl = build_flight_from_trajectory(df, f"{corridor.origin_icao}-{corridor.dest_icao}-SIM", ac_type)
                fl = estimate_fuel_and_co2(fl, aircraft_type=ac_type)
                fl_r = _inject_cocip_aircraft_vars(fl.resample_and_fill(freq="1min", drop=False), ac_type)

                from pycontrails.models.cocip import Cocip
                from pycontrails.models.humidity_scaling import ConstantHumidityScaling

                model = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling(rhi_adj=0.97))
                out_df = model.eval(source=fl_r).dataframe
                st.session_state["cocip_out"] = out_df
                st.session_state["cocip_fl"] = fl
                st.session_state["cocip_src"] = weather_src
            except Exception as e:
                st.error(f"CoCiP simulation failed: {e}")

    if "cocip_out" in st.session_state:
        out_df = st.session_state["cocip_out"]
        fl = st.session_state["cocip_fl"]
        co2 = float(fl["co2_kg"].sum())
        st.success(f"CoCiP simulation complete! Source: {st.session_state.get('cocip_src')}")
        sac_count = int((out_df["sac"] > 0).sum()) if "sac" in out_df.columns else 0
        ef_total = float(np.nansum(out_df["ef"].values)) if "ef" in out_df.columns else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("CO₂ Estimate", f"{co2:,.0f} kg")
        m2.metric("Contrail waypoints (SAC)", sac_count)
        m3.metric("Total EF", f"{ef_total:.2e} J")

        if {"latitude", "longitude"}.issubset(out_df.columns):
            st.map(out_df[["latitude", "longitude"]].dropna())
        if "ef" in out_df.columns:
            st.subheader("Energy Forcing along trajectory")
            st.area_chart(out_df[["ef"]].fillna(0.0).reset_index(drop=True))

# ═══════════════════════════════════════════════════════════════════════════════
# 4. ROUTE ADVISORY (FL290-FL430)
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Route Advisory (FL290–FL430)":
    st.title("🗺️ Route Advisory (FL290–FL430)")
    st.caption("Compares CO₂ and CoCiP Energy Forcing across 7 flight levels using live Open-Meteo (350–150 hPa).")

    corridor_name = st.selectbox("Corridor", corridor_names, key="adv_corridor")
    corridor = next(c for c in CORRIDORS if c.name == corridor_name)
    ac_type = st.selectbox("Aircraft type", ["A320", "A321", "B737", "B738"], key="adv_ac")
    use_live = st.checkbox("Use Live Open-Meteo Weather", value=True, key="adv_live")

    if st.button("🧭 Get Route Advisory", use_container_width=True):
        with st.spinner("Running CoCiP across FL290–FL430…"):
            try:
                advice = advise_route(corridor, aircraft_type=ac_type, use_live_weather=use_live)
                st.session_state["advice"] = advice
            except Exception as e:
                st.error(f"Route advisory failed: {e}")

    if "advice" in st.session_state:
        advice = st.session_state["advice"]
        st.success(f"Advisory ready! Source: {advice[0].get('weather_source', '')}")
        adv_df = pd.DataFrame(advice)
        st.dataframe(adv_df, use_container_width=True, hide_index=True)

        chart_df = adv_df.set_index("band_name")[["contrail_ef", "co2_kg"]]
        st.subheader("Contrail EF (J) by Flight Level")
        st.bar_chart(chart_df["contrail_ef"])
        st.subheader("CO₂ (kg) by Flight Level")
        st.bar_chart(chart_df["co2_kg"])

# ═══════════════════════════════════════════════════════════════════════════════
# 5. RESEARCH VALIDATION & ML RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Research Validation & ML":
    st.title("📊 Research Validation & ML Surrogate Results")
    st.caption("Displays verified experimental outputs saved by scripts/run_research_pipeline.py.")

    val_path = os.path.join(EXP_DIR, "weather_validation_summary.csv")
    trade_path = os.path.join(EXP_DIR, "route_tradeoff_fl290_fl430.csv")
    ml_path = os.path.join(EXP_DIR, "ml_surrogate_results.csv")
    live_path = os.path.join(EXP_DIR, "live_matched_flights.csv")

    if os.path.exists(val_path):
        st.subheader("1. Weather Validation (Open-Meteo vs ERA5 & GFS)")
        st.dataframe(pd.read_csv(val_path), use_container_width=True, hide_index=True)
    if os.path.exists(trade_path):
        st.subheader("2. Live Open-Meteo FL290–FL430 Trade-Off (A320)")
        st.dataframe(pd.read_csv(trade_path), use_container_width=True, hide_index=True)
    if os.path.exists(ml_path):
        st.subheader("3. Flight-Grouped (Zero-Leakage) ML Surrogate Results")
        st.dataframe(pd.read_csv(ml_path), use_container_width=True, hide_index=True)
    if os.path.exists(live_path):
        st.subheader("4. Latest Matched Live Flights Snapshot")
        st.dataframe(pd.read_csv(live_path).head(30), use_container_width=True, hide_index=True)

    if os.path.exists(FIG_DIR):
        st.subheader("5. Validation & Diagnostic Figures")
        figs = sorted([f for f in os.listdir(FIG_DIR) if f.endswith(".png")])
        for fg in figs:
            st.image(os.path.join(FIG_DIR, fg), caption=fg, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 6. ML PLAYGROUND
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Playground":
    st.title("🤖 ML Playground (Prototype Architectures)")
    tab1, tab2 = st.tabs(["Humidity Correction MLP", "Contrail U-Net"])

    with tab1:
        st.caption("Prototype MLP smoke test (future work: weak supervision from Himawari-9).")
        epochs = st.slider("Epochs", 20, 400, 120, step=20)
        n_samples = st.slider("Training samples", 200, 2000, 500, step=100)
        if st.button("▶️ Train Humidity MLP", use_container_width=True):
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler
            import torch.nn as nn

            rng = np.random.default_rng(0)
            X = rng.normal(size=(n_samples, 7))
            y = X[:, 0] * 0.8 + 0.1 * X[:, 1] ** 2 + rng.normal(scale=0.1, size=n_samples)
            Xs = StandardScaler().fit_transform(X)
            X_tr, X_v, y_tr, y_v = train_test_split(Xs, y, test_size=0.2, random_state=42)
            model = HumidityCorrectionNet(n_features=7)
            optim = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.MSELoss()
            Xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32).unsqueeze(-1)
            Xv, yv = torch.tensor(X_v, dtype=torch.float32), torch.tensor(y_v, dtype=torch.float32).unsqueeze(-1)
            tr_l, v_l = [], []
            for _ in range(epochs):
                model.train()
                optim.zero_grad()
                loss = loss_fn(model(Xt), yt)
                loss.backward()
                optim.step()
                tr_l.append(loss.item())
                model.eval()
                with torch.no_grad():
                    v_l.append(loss_fn(model(Xv), yv).item())
            st.success(f"Final Val MSE: {v_l[-1]:.4f}")
            st.line_chart(pd.DataFrame({"Train MSE": tr_l, "Val MSE": v_l}))

    with tab2:
        st.caption("Untrained forward-pass check of ContrailUNet (pretraining source: OpenContrails).")
        base_ch = st.select_slider("Base channels", [8, 16, 32], value=16)
        in_ch = st.radio("Input channels (satellite bands)", [3, 4], horizontal=True)
        if st.button("▶️ Run U-Net Forward Pass", use_container_width=True):
            model = ContrailUNet(in_channels=in_ch, base_channels=base_ch)
            with torch.no_grad():
                out = model(torch.randn(1, in_ch, 256, 256))
            st.metric("Output shape", str(tuple(out.shape)))
            st.image(out.squeeze().numpy(), clamp=True, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 7. DATASET BROWSER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Dataset Browser":
    st.title("📦 OpenContrails Dataset Browser")
    limit = st.slider("Records to list", 5, 50, 20)
    if st.button("📂 List Dataset Records", use_container_width=True):
        with st.spinner("Listing GCS bucket…"):
            try:
                from data.opencontrails_loader import list_available_records
                records = list_available_records(limit=limit)
                st.session_state["oc_records"] = records
            except Exception as e:
                st.error(f"Could not list bucket: {e}")
    if "oc_records" in st.session_state:
        st.dataframe(pd.DataFrame({"Record path": st.session_state["oc_records"]}), use_container_width=True, hide_index=True)
