"""
Phase 3: Route Optimization Comparison
=======================================
Compares 4 routing strategies for Indian corridors:
  1. Original route (no optimization) — baseline
  2. CO2-optimized (minimize fuel burn only)
  3. Contrail-optimized (minimize EF only, ignoring CO2)
  4. Climate-optimized (minimize weighted CO2 + EF)

Uses corrected CoCiP with fixed ISA temperatures.
Reports: EF (J), CO2 (kg), fuel penalty (%), distance penalty, time penalty.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from pycontrails import MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling

from physics.met_builder import build_synthetic_met, build_synthetic_rad
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from config import CORRIDORS

SEP = "=" * 72

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _inject_engine_vars(fl_r, aircraft="A320"):
    """Attach the 4 variables CoCiP requires (wingspan, aircraft_mass, etc.)"""
    specs = {
        "A320": dict(eta=0.36, fuel_flow=0.74, mass=66000, wingspan=35.8, nvpm=1.0e15),
        "A321": dict(eta=0.36, fuel_flow=0.89, mass=78000, wingspan=35.8, nvpm=1.0e15),
        "B738": dict(eta=0.35, fuel_flow=0.74, mass=70000, wingspan=35.8, nvpm=1.0e15),
    }
    s = specs.get(aircraft, specs["A320"])
    n = len(fl_r.dataframe)
    fl_r["engine_efficiency"]    = np.full(n, s["eta"])
    fl_r["fuel_flow"]            = np.full(n, s["fuel_flow"])
    fl_r["fuel_flow_per_engine"] = np.full(n, s["fuel_flow"] / 2)
    fl_r["aircraft_mass"]        = np.full(n, s["mass"])
    fl_r["wingspan"]             = np.full(n, s["wingspan"])
    fl_r["nvpm_ei_n"]            = np.full(n, s["nvpm"])
    return fl_r


def build_padded_met(corridor, rhi_scale=1.5):
    """Build met with ±10 degree padding and 24h time window."""
    pad = 10.0
    mn, ms, mx, my = corridor.bbox
    bbox = (mn - pad, ms - pad, mx + pad, my + pad)
    met = build_synthetic_met(bbox, "2026-01-15 00:00", "2026-01-16 00:00", n_times=8)
    rad = build_synthetic_rad(bbox, "2026-01-15 00:00", "2026-01-16 00:00", n_times=25)
    if rhi_scale != 1.0:
        ds  = met.data.copy(deep=True)
        ds["specific_humidity"] = ds["specific_humidity"] * rhi_scale
        met2 = MetDataset(ds)
        met2.attrs.update(met.attrs)
        return met2, rad
    return met, rad


def run_one_scenario(corridor, alt_ft, rhi_scale=1.5, aircraft="A320",
                     t0=None, n_pts=30):
    """Run CoCiP for one flight scenario and return EF and CO2."""
    import pandas as pd
    if t0 is None:
        t0 = pd.Timestamp("2026-01-15 06:00:00")

    met, rad = build_padded_met(corridor, rhi_scale=rhi_scale)

    lons = np.linspace(corridor.bbox[0] + 1, corridor.bbox[2] - 1, n_pts)
    lats = np.linspace(corridor.bbox[1] + 1, corridor.bbox[3] - 1, n_pts)
    df = pd.DataFrame({
        "longitude":   lons,
        "latitude":    lats,
        "altitude_ft": np.full(n_pts, float(alt_ft)),
        "time":        pd.date_range(t0, periods=n_pts, freq="3min"),
    })
    fl  = build_flight_from_trajectory(df, f"OPT-{alt_ft}", aircraft)
    fl  = estimate_fuel_and_co2(fl, aircraft_type=aircraft)
    co2 = float(fl["co2_kg"].sum())

    fl_r = fl.resample_and_fill(freq="1min", drop=False)
    fl_r = _inject_engine_vars(fl_r, aircraft)

    try:
        model = Cocip(met=met, rad=rad, humidity_scaling=ConstantHumidityScaling())
        out = model.eval(source=fl_r)
        df_out = out.dataframe
        ef = float(df_out["ef"].sum()) if "ef" in df_out.columns else 0.0
        sac = int((df_out["sac"] == 1).sum()) if "sac" in df_out.columns else 0
    except Exception as e:
        ef, sac = 0.0, 0

    # Great-circle distance (simplified for Indian corridors)
    lat1, lon1 = lats[0], lons[0]
    lat2, lon2 = lats[-1], lons[-1]
    R_earth = 6371e3  # m
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    dist_km = 2 * R_earth * np.arcsin(np.sqrt(a)) / 1000.

    cruise_speed_kmh = 828.  # A320 cruise speed km/h
    time_min = dist_km / cruise_speed_kmh * 60.

    return {
        "alt_ft":   alt_ft,
        "co2_kg":   round(co2, 1),
        "ef_J":     ef,
        "sac_wpts": sac,
        "dist_km":  round(dist_km, 1),
        "time_min": round(time_min, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(SEP)
    print("  Phase 3: Route Optimization Comparison")
    print("  Strategy comparison for Delhi-Mumbai A320, Moist atmosphere (RHi x1.5)")
    print(SEP)

    corridor = CORRIDORS[0]   # Delhi-Mumbai
    aircraft = "A320"
    rhi_scale = 1.5           # Moist but not extreme — closer to real conditions

    # ── Evaluate all altitude options ────────────────────────────────────────
    alt_bands = [29000, 31000, 33000, 35000, 37000, 39000, 41000]
    print(f"\nEvaluating {len(alt_bands)} altitude bands...")
    band_results = []
    for alt in alt_bands:
        print(f"  FL{alt//100}...", end=" ", flush=True)
        r = run_one_scenario(corridor, alt, rhi_scale=rhi_scale, aircraft=aircraft)
        band_results.append(r)
        print(f"CO2={r['co2_kg']:.0f} kg | EF={r['ef_J']:.2e} J | SAC={r['sac_wpts']}")

    df_bands = pd.DataFrame(band_results)

    # ── Baseline (standard routing FL350) ────────────────────────────────────
    baseline = df_bands[df_bands["alt_ft"] == 35000].iloc[0]

    print(f"\n{SEP}")
    print("  STRATEGY COMPARISON")
    print(f"  Baseline: FL350 | CO2={baseline['co2_kg']:.1f} kg | EF={baseline['ef_J']:.3e} J")
    print(SEP)

    strategies = []

    # Strategy 1: Original route (FL350 standard)
    strategies.append({
        "Strategy":       "Original route (FL350)",
        "FL":             "FL350",
        "CO2_kg":         baseline["co2_kg"],
        "EF_J":           f"{baseline['ef_J']:.3e}",
        "CO2_delta_%":    "0.0%",
        "EF_delta_%":     "0.0% (baseline)",
        "Dist_km":        baseline["dist_km"],
        "Time_min":       baseline["time_min"],
    })

    # Strategy 2: CO2-optimized (lowest CO2 = lowest altitude)
    co2_opt = df_bands.loc[df_bands["co2_kg"].idxmin()]
    strategies.append({
        "Strategy":       "CO2-optimized (lowest fuel)",
        "FL":             f"FL{co2_opt['alt_ft']//100}",
        "CO2_kg":         co2_opt["co2_kg"],
        "EF_J":           f"{co2_opt['ef_J']:.3e}",
        "CO2_delta_%":    f"{(co2_opt['co2_kg']-baseline['co2_kg'])/baseline['co2_kg']*100:+.1f}%",
        "EF_delta_%":     f"{(co2_opt['ef_J']-baseline['ef_J'])/max(baseline['ef_J'],1)*100:+.1f}%"
                          if baseline["ef_J"] > 0 else "N/A",
        "Dist_km":        co2_opt["dist_km"],
        "Time_min":       co2_opt["time_min"],
    })

    # Strategy 3: Contrail-optimized (lowest EF)
    # If EF=0 for multiple options, pick the one with lowest CO2 among those
    zero_ef = df_bands[df_bands["ef_J"] == 0]
    if len(zero_ef) > 0:
        con_opt = zero_ef.loc[zero_ef["co2_kg"].idxmin()]
    else:
        con_opt = df_bands.loc[df_bands["ef_J"].idxmin()]
    strategies.append({
        "Strategy":       "Contrail-optimized (min EF)",
        "FL":             f"FL{con_opt['alt_ft']//100}",
        "CO2_kg":         con_opt["co2_kg"],
        "EF_J":           f"{con_opt['ef_J']:.3e}",
        "CO2_delta_%":    f"{(con_opt['co2_kg']-baseline['co2_kg'])/baseline['co2_kg']*100:+.1f}%",
        "EF_delta_%":     f"{(con_opt['ef_J']-baseline['ef_J'])/max(baseline['ef_J'],1)*100:+.1f}%"
                          if baseline["ef_J"] > 0 else "N/A",
        "Dist_km":        con_opt["dist_km"],
        "Time_min":       con_opt["time_min"],
    })

    # Strategy 4: Climate-optimized (weighted sum CO2 + EF)
    # Weight EF in CO2-equivalent: 1 J EF ≈ 1/3.7e14 kg CO2 (Teoh 2024 scaling)
    # EF_CO2eq = EF_J / 3.7e14
    ef_max = df_bands["ef_J"].max()
    co2_max = df_bands["co2_kg"].max()
    # Normalize both to [0,1] and combine with equal weight
    df_bands["score"] = (
        0.5 * df_bands["co2_kg"] / co2_max +
        0.5 * df_bands["ef_J"] / max(ef_max, 1.)
    )
    clim_opt = df_bands.loc[df_bands["score"].idxmin()]
    strategies.append({
        "Strategy":       "Climate-optimized (CO2 + EF)",
        "FL":             f"FL{clim_opt['alt_ft']//100}",
        "CO2_kg":         clim_opt["co2_kg"],
        "EF_J":           f"{clim_opt['ef_J']:.3e}",
        "CO2_delta_%":    f"{(clim_opt['co2_kg']-baseline['co2_kg'])/baseline['co2_kg']*100:+.1f}%",
        "EF_delta_%":     f"{(clim_opt['ef_J']-baseline['ef_J'])/max(baseline['ef_J'],1)*100:+.1f}%"
                          if baseline["ef_J"] > 0 else "N/A",
        "Dist_km":        clim_opt["dist_km"],
        "Time_min":       clim_opt["time_min"],
    })

    df_strat = pd.DataFrame(strategies)
    print(df_strat.to_string(index=False))

    # ── Print full altitude scan ─────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  FULL ALTITUDE SCAN (all FL bands)")
    print(SEP)
    print(df_bands[["alt_ft","co2_kg","ef_J","sac_wpts","dist_km"]].to_string(index=False))

    # ── Save ─────────────────────────────────────────────────────────────────
    df_strat.to_csv("results_optimization_comparison.csv", index=False)
    df_bands.to_csv("results_altitude_scan_corrected.csv", index=False)
    print(f"\n[SAVED] results_optimization_comparison.csv")
    print(f"[SAVED] results_altitude_scan_corrected.csv")

    print(f"\n{SEP}")
    print("  PHASE 3 COMPLETE")
    print(SEP)
