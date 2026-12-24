# IndiaContrail — Preliminary Research & Validation Report

**Date:** 2026-12-23  
**Scope:** Indian Domestic Trunk Corridors (`Delhi–Mumbai VIDP–VABB`, `Bengaluru–Delhi VOBL–VIDP`, `Chennai–Kolkata VOMM–VECC`)  
**Vertical Coverage:** `350–150 hPa` (~27,800 ft to ~46,100 ft, including `FL290–FL430`)

---

## 1. System & Methodology Summary

1. **Thermodynamics (`physics/thermo.py`):**
   - Analytical ICAO Doc 7488 ISA temperature profile (`isa_temperature_K`).
   - Murphy & Koop (2005) saturation vapor pressures over ice ($e_{si}$) and liquid water ($e_{sw}$), exact `RH_water -> RHi` conversion (`rh_water_to_rhi_pct`), and `RHi <-> specific_humidity` conversion.
   - Schumann (1996) Schmidt–Appleman Criterion (`SAC`) + Ice-Supersaturated Region (`ISSR`, $\mathrm{RH}_i \ge 100\%$) classification.
2. **Data Acquisition (`data/`):**
   - **Aircraft trajectories (`opensky_client.py`):** Live ADS-B state vectors over all 3 corridors, cleaned (`on_ground` removed, valid altitudes only, deduplicated, geometric/barometric altitude normalized).
   - **Live & Historical-Forecast Weather (`openmeteo_client.py`):** Batched `4×4` corridor pressure-level grids across `[350, 300, 250, 225, 200, 175, 150]` hPa with OS trust-store TLS verification.
   - **4D NWP Reference Slices (`local_data/`):** Cached ECMWF ERA5 Monsoon (`2026-08-01`, `300–175 hPa`) and NOAA GFS Winter (`2026-01-15 12Z`, `300–200 hPa`).
3. **Flight–Weather Matching (`physics/data_matching.py`):**
   - Linear interpolation in `(time, latitude, longitude)` followed by vertical interpolation against real `geopotential_height_m` up to `150 hPa` (`~46,100 ft`). Missing or out-of-domain points remain `NaN` (never replaced with `0`).
4. **CoCiP & Route Optimization (`physics/cocip_runner.py`, `physics/route_advisor.py`):**
   - `pycontrails` CoCiP (`rhi_adj = 0.97`) + `OpenAP` fuel/$\mathrm{CO_2}$ (`3.16 kg CO2 / kg fuel`) with coordinate- and time-resolved astronomic TOA solar radiation (`pycontrails.physics.geo.solar_direct_radiation`).
5. **Product Layer (`api/main.py`, `app.py`) & Verification (`tests/test_suite.py`):**
   - FastAPI v2.1.0 and 7-page Streamlit dashboard wired to live Open-Meteo `350–150 hPa` + OpenSky matching (with explicit synthetic ISA fallback flag).

---

## 2. Live Flight Matching Results (`experiments/live_matched_flights.csv`)

- **Total cleaned airborne aircraft:** **228**
- **Inside `350–150 hPa` vertical & horizontal weather grid:** **123** (remaining aircraft were climbing/descending below `350 hPa`)
- **Aircraft at or above `40,000 ft` matched successfully:** **16**
- **Conditions across matched flights:** **43** SAC satisfied, **16** ISSR ($\mathrm{RH}_i \ge 100\%$), **8** Persistent Contrail Conditions (`SAC + ISSR`).

| Corridor | Total Airborne | In-Domain (`350–150 hPa`) | `>= 40,000 ft` | SAC+ | ISSR | Persistent (`SAC + ISSR`) |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru–Delhi | 65 | 23 | 3 | 12 | 1 | 1 |
| Chennai–Kolkata | 56 | 39 | 7 | 11 | 14 | 6 |
| Delhi–Mumbai | 107 | 61 | 6 | 20 | 1 | 1 |

---

## 3. Weather Validation: Open-Meteo vs. ERA5 & GFS (`experiments/weather_validation_summary.csv`)

*(ERA5 is treated as the meteorological reference dataset, not perfect ground truth.)*

| Comparison | Level (hPa) | $n$ | $T$ Bias (K) | $T$ MAE (K) | $T$ RMSE (K) | $\mathrm{RH}_i$ Bias (%) | $\mathrm{RH}_i$ MAE (%) | $\mathrm{RH}_i$ RMSE (%) | ISSR Acc | ISSR F1 | SAC Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Open-Meteo vs. ERA5 (`2026-08-01`) | 175 | 64 | -0.165 | 0.368 | 0.467 | +44.00 | 48.93 | 57.80 | 0.5312 | 0.4444 | 1.0000 |
| Open-Meteo vs. ERA5 (`2026-08-01`) | 200 | 64 | +0.102 | 0.440 | 0.554 | +4.29 | 15.02 | 20.62 | 0.8438 | 0.5455 | 0.9531 |
| Open-Meteo vs. ERA5 (`2026-08-01`) | 225 | 64 | -0.205 | 0.335 | 0.456 | +36.81 | 38.12 | 47.33 | 0.5938 | 0.3158 | 0.9219 |
| Open-Meteo vs. ERA5 (`2026-08-01`) | 250 | 64 | +0.139 | 0.337 | 0.443 | -0.09 | 13.87 | 17.88 | 0.8750 | 0.0000 | 1.0000 |
| Open-Meteo vs. ERA5 (`2026-08-01`) | 300 | 64 | -0.145 | 0.344 | 0.441 | +2.79 | 10.44 | 15.94 | 0.9531 | 0.4000 | 1.0000 |
| **Open-Meteo vs. ERA5 (`2026-08-01`)** | **ALL** | **320** | **-0.055** | **0.365** | **0.474** | **+17.56** | **25.28** | **36.28** | **0.7594** | **0.3937** | **0.9750** |
| **Open-Meteo vs. GFS (`2026-01-15 12Z`)** | **ALL** | **48** | **+0.171** | **0.476** | **0.605** | **+1.09** | **5.53** | **8.29** | **0.9583** | **0.0000** | **0.9792** |

**Key finding:** Temperature and SAC agreement are high across both comparisons (`T RMSE <= 0.61 K`, `SAC accuracy >= 97.5%`). However, upper-tropospheric monsoon `RHi` diverges substantially between Open-Meteo historical forecasts and ERA5 at `225–175 hPa` (`+36.8%` to `+44.0%` bias), driving moderate ISSR agreement (`F1 = 0.3937`) and confirming humidity as the dominant uncertainty source.

---

## 4. 4D CoCiP Simulations & FL290–FL430 Trade-Off (`experiments/cocip_all_runs.csv`, `experiments/route_tradeoff_fl290_fl430.csv`)

- **Total 4D CoCiP simulations executed:** **189 / 189 succeeded** (`126` Live Open-Meteo `350–150 hPa`, `48` ERA5 Monsoon, `15` GFS Winter).
- **Non-zero EF cases:** `41` (`30` net warming `EF > 0`).
- **Live Open-Meteo (`2026-12-23`, A320 4-window diurnal mean):**
  - **Bengaluru–Delhi:** `FL370` yields peak mean warming (`+1.07e14 J`, `CO2 = 10,604.8 kg`), whereas `FL390` (`10,651.4 kg CO2`, `+0.44%`) yields net cooling (`-5.54e11 J`) and `FL430` yields `0.0 J`.
  - **Chennai–Kolkata:** `FL410` (`10,702.1 kg CO2`) produces strong warming (`+5.40e14 J` mean, `+1.14e15 J` max at `141.2%` mean $\mathrm{RH}_i$), whereas stepping down to `FL390` (`10,651.4 kg CO2`, `-0.47%` $\mathrm{CO_2}$) flips mean EF to `-6.58e12 J`, and `FL350` (`-1.31%` $\mathrm{CO_2}$) eliminates contrails (`0.0 J`).
  - **Delhi–Mumbai:** Dry winter profile across `FL290–FL390` (`0.0 J`) and `FL430` (`0.0 J`), with mild cooling at `FL410` (`-2.29e13 J`).

---

## 5. Non-Leaky Flight-Grouped ML Surrogate (`experiments/ml_surrogate_results.csv`)

Evaluated strictly via 5-fold `GroupKFold` grouped by `flight_case_id` (`n = 189` runs across `29` distinct flight cases):

| Task | Model | MAE ($10^{12}$ J) | RMSE ($10^{12}$ J) | $R^2$ | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Warming Classification (`EF > 0`) | LogisticRegression (Baseline) | — | — | — | 0.7719 | 0.9631 | 0.8050 |
| Warming Classification (`EF > 0`) | **RandomForestClassifier** | — | — | — | **0.8070** | **0.9789** | 0.9064 |
| Warming Classification (`EF > 0`) | HistGradientBoostingClassifier | — | — | — | 0.7931 | 0.9744 | **0.9096** |
| Continuous EF Regression | Ridge (Baseline) | 90.89 | 180.95 | -0.0550 | — | — | — |
| Continuous EF Regression | RandomForestRegressor | **45.27** | 185.86 | -0.1129 | — | — | — |
| Continuous EF Regression | **HistGradientBoostingRegressor** | 60.21 | **154.37** | **0.2323** | — | — | — |
| Continuous EF Regression | MLPRegressor (64-32) | 70.01 | 191.62 | -0.1830 | — | — | — |

**Honest Interpretation:** Under strict flight-case holdouts, classifiers reliably identify net-warming flights (`ROC-AUC = 0.9789`, `PR-AUC = 0.9096`). However, continuous `EF` regression shows modest out-of-fold $R^2 = 0.2323$ because `EF` is zero-inflated and heavy-tailed (`-754` to `+1,143 × 10^12 J`) with only 29 flight cases—indicating that a much larger multi-date CoCiP corpus is required before relying on a regression surrogate for exact Joule predictions.

---

## 6. Generated Figures (`experiments/figures/`)

- `fig1_openmeteo_vs_era5_validation.png` — Temperature and $\mathrm{RH}_i$ bias/RMSE profiles across `300–175 hPa`
- `fig2_live_corridor_flights.png` — Live OpenSky aircraft matched with Open-Meteo $\mathrm{RH}_i$ & SAC (including `>= 40,000 ft`)
- `fig3_cocip_fl290_fl430_tradeoff.png` — Live Open-Meteo `350–150 hPa` CoCiP EF across `FL290–FL430`
- `fig4_ml_surrogate_parity.png` — Flight-grouped `GroupKFold` out-of-fold parity plot

---

## 7. Known Limitations & Future Work

1. **Historical OpenSky bulk tracks:** OpenSky Trino credentials (`OPENSKY_TRINO_USERNAME`) were unset, so trajectory analysis used live OpenSky REST snapshots rather than multi-month archived tracks.
2. **Temporal breadth:** Weather validation covers 2 historical NWP dates (`2026-08-01` ERA5 and `2026-01-15` GFS) plus live `2026-12-23` forecasts; multi-season sampling is needed for climatological generalization.
3. **Open-Meteo CoCiP approximation:** Open-Meteo pressure-level responses omit vertical velocity ($\omega$) and cloud-ice water content, which are zero-filled when building 4D `MetDataset` objects for live CoCiP runs.
4. **Deferred extensions:** Himawari-9 U-Net transfer learning (`ml/contrail_unet.py`) and weakly supervised `HumidityCorrectionNet` debiasing (`ml/humidity_correction.py`) remain future research extensions.
