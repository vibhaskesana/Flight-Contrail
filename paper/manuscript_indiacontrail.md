# Climate-Aware Contrail Prediction and Flight-Level Optimization over Indian Airspace: Real Numerical Weather Analysis, Diurnal Radiative Asymmetry, and Machine Learning Surrogate Modeling

**Authors:** Kaushik (23BDS0339) and Vibha Kesana  
**Affiliation:** School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Vellore, India

---

## Abstract

Aviation contrail cirrus accounts for a substantial share of anthropogenic aviation radiative forcing, yet operational avoidance studies have concentrated predominantly on North Atlantic and European mid-latitude corridors. This study presents an audited, physics-based and machine-learning-accelerated framework for contrail formation, persistence, and flight-level climate optimization across three high-density Indian domestic trunk corridors: Delhi–Mumbai (`VIDP–VABB`), Bengaluru–Delhi (`VOBL–VIDP`), and Chennai–Kolkata (`VOMM–VECC`). Following a rigorous domain audit that resolved an **18.58 K** International Standard Atmosphere (ISA) interpolation defect at 300 hPa and validated OpenAP fuel-burn $\mathrm{CO_2}$ estimates within **+0.38%** of benchmark values (**12,674.5 kg** vs. 12,627 kg for an A320 at FL350), we evaluate Contrail Cirrus Prediction (CoCiP) simulations against both real **ECMWF ERA5 Monsoon reanalysis** (1 August 2026) and real **NOAA GFS Winter forecasts** (15 January 2026). Real upper-tropospheric profiles over India are **8.28 K to 19.28 K warmer** than mid-latitude ICAO Doc 7488 ISA between 300 hPa and 200 hPa, elevating the monsoon persistent contrail zone (PCZ) to 200–175 hPa (**17.31%–28.64%** domain coverage under $r_{\mathrm{adj}}=0.97$) while rendering FL310–FL400 contrail-free in real ERA5 monsoon simulations. Consequently, stepping down a Delhi–Mumbai flight from FL410 to FL390 eliminates 100% of monsoon contrail Energy Forcing ($\mathrm{EF} = 4.60 \times 10^{12}\text{ J} \rightarrow 0\text{ J}$ at 06:00 UTC) while simultaneously reducing $\mathrm{CO_2}$ burn by **0.47%**. Incorporating physically consistent astronomic solar radiation reveals sharp diurnal sign-switching: in moist parametric conditions (DEL–BOM, FL350), dawn departures (06:30 IST) yield net cooling ($\mathrm{EF} = -4.86 \times 10^{14}\text{ J}$), whereas dusk departures (17:30 IST) produce peak warming ($\mathrm{EF} = +7.83 \times 10^{14}\text{ J}$); on real ERA5 FL410, post-sunset EF ($2.98 \times 10^{12}\text{ J}$) exceeds morning EF ($1.63 \times 10^{11}\text{ J}$) by **18.3×**. Finally, we benchmark non-circular machine learning models on two held-out tasks: (i) 6-hour-ahead real ERA5 PCZ forecasting (`12Z→18Z` holdout), where a Physics-Guided Hybrid (`HGBC+MLP` with Eulerian advection and vertical shear) achieves **ROC-AUC = 0.9374** and **PR-AUC = 0.5692** (+100% over persistence), and (ii) fast CoCiP EF surrogate modeling ($n=418$ trajectories), where an MLP regressor achieves **$R^2 = 0.9518$** and Gradient Boosting classifies net warming ($\mathrm{EF} > 0$) with **ROC-AUC = 0.9981** (**ECE = 0.0173**) in **3.28 ms per flight**, enabling real-time climate-aware dispatch screening.

---

## 1. Introduction

Non-$\mathrm{CO_2}$ effects from civil aviation—principally persistent contrail cirrus—contribute a larger effective radiative forcing (57.4 mW/m²) than cumulative aviation $\mathrm{CO_2}$ emissions (34.3 mW/m²) (Lee et al., 2021). Global contrail simulations by Teoh et al. (2024) estimate total contrail Energy Forcing (EF) at $5.7 \times 10^{20}\text{ J/yr}$ across 2019–2021, with roughly 2% of flights responsible for 80% of net warming. Because contrail persistence requires cold air satisfying the Schmidt–Appleman Criterion (SAC; Schumann, 1996) embedded within ice-supersaturated regions (ISSRs, $\mathrm{RH}_i \ge 100\%$), tactical vertical diversions of ±2,000–4,000 ft can avoid high-forcing layers with modest fuel penalties (Teoh et al., 2020; Rosenow et al., 2018; Avila et al., 2019). Teoh et al. (2020) demonstrated a 59% reduction in contrail EF across UK airspace at only a +0.014% fleet fuel penalty, while Avila et al. (2019) reported up to 70% reductions in contrail-forming flight time over the contiguous United States.

Despite rapid aviation growth across South Asia, contrail modeling and route-optimization studies remain concentrated in North Atlantic, European, and North American mid-latitude airspaces (Meijer et al., 2022; Rosenow & Fricke, 2019). Subtropical and monsoon Asia exhibit fundamentally different upper-tropospheric thermodynamics—a higher tropical tropopause, intense summer monsoon latent heating, and strong winter subtropical westerly jets—making direct extrapolation of mid-latitude flight-level rules unreliable. Moreover, two modeling challenges constrain deployment:
1. **NWP Humidity Bias:** ERA5 systematically underpredicts upper-tropospheric $\mathrm{RH}_i$ by 5–15% relative to IAGOS aircraft hygrometers (Petzold et al., 2020; Reutter et al., 2020), limiting raw SAC/ISSR contrail prediction accuracy to ~65% (Gierens et al., 2020; Hofer et al., 2024) and motivating ML UTLS humidity debiasing (Wang et al., 2025; Antonopoulos et al., 2026).
2. **Computational Latency & Circular ML Evaluation:** Lagrangian CoCiP advection (Schumann, 2012) requires seconds per flight, motivating fast surrogates. Conversely, evaluating ML classifiers on synthetic labels generated deterministically from analytical SAC formulas yields trivial $F_1 \approx 1.0$ without atmospheric predictive utility.

This paper addresses these gaps through four contributions: (1) physics auditing and resolution of an 18.58 K ISA defect plus silent FL290 grid masking; (2) real ECMWF ERA5 Monsoon vs. NOAA GFS Winter thermodynamic characterization over Delhi–Mumbai; (3) diurnal SW/LW switching and multi-corridor Pareto optimization; and (4) non-circular ML benchmarks for 6-hour-ahead real ERA5 PCZ forecasting and millisecond-scale CoCiP EF surrogate modeling.

---

## 2. Data and Methodology

### 2.1 Study Corridors and Fleet Models
We analyze three Indian domestic trunk corridors:
- **Delhi–Mumbai (`VIDP–VABB`):** 68.0°–78.0°E, 15.0°–29.5°N
- **Bengaluru–Delhi (`VOBL–VIDP`):** 75.5°–78.5°E, 12.5°–29.5°N
- **Chennai–Kolkata (`VOMM–VECC`):** 80.0°–89.0°E, 12.5°–23.0°N

Aircraft performance is modeled with `OpenAP` (Sun et al., 2020) and `pycontrails` for Airbus A320 (mass 66,000 kg, $\eta=0.36$, fuel flow 0.74 kg/s), Airbus A321 (78,000 kg, $\eta=0.36$, 0.89 kg/s), and Boeing 737-800 (70,000 kg, $\eta=0.35$, 0.74 kg/s), with wingspan 35.8 m, $\mathrm{EI}_{\mathrm{nvPM}} = 1.0\times 10^{15}\text{ kg}^{-1}$, $\mathrm{EI}_{\mathrm{H_2O}} = 1.25\text{ kg/kg}$, and $\mathrm{CO_2}$ emission index 3.16 kg/kg.

### 2.2 Physics Audit, ISA Correction, and Grid Extension
Auditing `physics/met_builder.py` uncovered that `numpy.interp` had been invoked with descending pressure levels (`ref_p[::-1]`), breaking strict monotonicity and returning ~209 K across 300–175 hPa (−18.58 K bias at 300 hPa). Replacing this with the analytical ICAO Doc 7488 Standard Atmosphere formula ($T = 288.15\,(p/1013.25)^{RL/g}$ for $p \ge 226.32\text{ hPa}$; $216.65\text{ K}$ for $p < 226.32\text{ hPa}$) eliminated all >1% deviations. A second audit caught that FL290 (29,000 ft ≈ 314.9 hPa) fell outside the 300–175 hPa grid, triggering domain-intersection exceptions silently caught as zero forcing in batch scripts; extending the grid to 350 hPa ensures FL290 is physically evaluated inside the domain.

### 2.3 Real NWP Datasets and Diurnal Radiation Coupling
Two local 0.25° × 0.25° (59 × 41) NWP datasets over Delhi–Mumbai provide real-atmosphere validation:
- **Real ECMWF ERA5 Monsoon Reanalysis:** 1 August 2026 (00:00, 06:00, 12:00, 18:00 UTC) at 300, 250, 225, 200, and 175 hPa (48,380 4D grid cells).
- **Real NOAA GFS Winter 12h Forecast:** 15 January 2026 valid 12:00 UTC at 300, 250, and 200 hPa (7,257 cells), held quasi-steady over 12:00–18:00 UTC for CoCiP advection.

We compute $\mathrm{RH}_i$ via Murphy–Koop ice saturation, evaluate dry-bias sensitivity via `ConstantHumidityScaling` ($r_{\mathrm{adj}} \in \{1.00, 0.97, 0.90, 0.85\}$), and couple CoCiP (Schumann, 2012) with coordinate- and time-resolved astronomic TOA radiation via `pycontrails.physics.geo.solar_direct_radiation` ($\alpha_p = 0.30$, $\mathrm{OLR} = 240\text{ W/m}^2$ clear-sky; plus monsoon cloud sensitivity $\alpha_p = 0.35$, $\mathrm{OLR} = 180\text{ W/m}^2$).

### 2.4 Non-Circular ML Benchmarks
1. **Benchmark 1 (Real ERA5 6h-Ahead ISSR/PCZ Forecasting):** Train on `00Z→06Z` and `06Z→12Z` transitions ($n=24,190$); strictly evaluate on future `12Z→18Z` ($n=12,095$). Models include Persistence Baseline, Logistic Regression, Random Forest, Gradient Boosting (`GBC`), `HistGradientBoosting` (`HGBC`), `MLP (64-32)`, and a `Physics-Guided Hybrid (HGBC+MLP)` fed Eulerian advection ($-u\partial_x T - v\partial_y T$, $-u\partial_x q - v\partial_y q$), vertical wind shear, and SAC temperature margin ($T - T_c$).
2. **Benchmark 2 (CoCiP EF Surrogate):** Across $n=418$ diurnal and real-NWP CoCiP runs (27.5% net warming $\mathrm{EF} > 0$), evaluate 5-fold out-of-fold net-warming classification and continuous EF regression ($10^{14}\text{ J}$).

---

## 3. Results

### 3.1 Physics Audit and OpenAP CO₂ Validation
Post-fix ICAO ISA shows 0/5 levels with >1% error. OpenAP fuel/CO₂ at FL350 (DEL–BOM) yields **12,674.5 kg CO₂** (A320, +0.38% vs. 12,627 kg OpenAP benchmark), **13,337.2 kg** (B738), and **15,570.4 kg** (A321).

### 3.2 Real Winter GFS vs. Monsoon ERA5 vs. ICAO ISA Profiles

| Dataset | $p$ (hPa) | $T_{\mathrm{mean}}$ (K) | $\Delta T_{\mathrm{ISA}}$ (K) | $\mathrm{RH}_i$ mean (%) | Wind mean (m/s) | SAC (%) | ISSR (%) | PCZ ($r_{\mathrm{adj}}$: 1.00 / 0.97 / 0.90) |
|---|---|---|---|---|---|---|---|---|
| ERA5 Monsoon | 300 | 247.87 | +19.28 | 48.1 | 7.8 | 0.00 | 3.81 | 0.00 / 0.00 / 0.00 |
| ERA5 Monsoon | 250 | 237.97 | +17.18 | 58.6 | 10.1 | 0.00 | 8.72 | 0.00 / 0.00 / 0.00 |
| ERA5 Monsoon | 225 | 232.29 | +15.64 | 58.8 | 11.4 | 37.49 | 7.93 | 2.61 / 4.63 / 6.97 |
| ERA5 Monsoon | 200 | 225.85 | +9.20 | 65.5 | 12.6 | 100.0 | 12.10 | 12.10 / 17.31 / 22.56 |
| ERA5 Monsoon | 175 | 218.67 | +2.02 | 74.2 | 14.4 | 100.0 | 21.95 | 21.95 / 28.64 / 37.00 |
| GFS Winter | 300 | 236.87 | +8.28 | 34.0 | 30.8 | 38.94 | 0.00 | 0.00 / 2.36 / 5.37 |
| GFS Winter | 250 | 229.46 | +8.67 | 27.2 | 37.1 | 72.39 | 0.00 | 0.00 / 3.47 / 5.91 |
| GFS Winter | 200 | 219.71 | +3.06 | 20.0 | 41.7 | 100.0 | 0.00 | 0.00 / 0.00 / 0.00 |

![NWP Profiles](figures/fig1_nwp_profiles.png)

### 3.3 Real-ERA5 Monsoon and Real-GFS Winter CoCiP Optimization
On real ERA5 Monsoon (1 August 2026), **FL310–FL400 produce zero contrail EF** across all six departure windows (00:30–13:30 UTC). Persistent contrails appear exclusively at **FL410**:
- **03:00 UTC (08:30 IST):** $\mathrm{RF}_{\mathrm{LW}}=+2.56$, $\mathrm{RF}_{\mathrm{SW}}=-2.69\text{ W/m}^2$, $\mathrm{EF}=+1.63\times 10^{11}\text{ J}$ (A320); **A321 flips to cooling** ($\mathrm{EF}=-1.15\times 10^{11}\text{ J}$); **monsoon cloud OLR=180 flips A320 to cooling** ($\mathrm{EF}=-5.15\times 10^{11}\text{ J}$).
- **06:00 UTC (11:30 IST):** Peak clear-sky $\mathrm{EF}=+4.60\times 10^{12}\text{ J}$ (5.48 h contrail age).
- **13:30 UTC (19:00 IST, post-sunset):** $\mathrm{RF}_{\mathrm{SW}}=0$, $\mathrm{RF}_{\mathrm{LW}}=+9.21\text{ W/m}^2$, $\mathrm{EF}=+2.98\times 10^{12}\text{ J}$ ($18.3\times$ morning EF), rising $5.4\times$ to **$+1.62\times 10^{13}\text{ J}$** under $r_{\mathrm{adj}}=0.90$.
- **Monsoon Optimization Policy:** Stepping down from FL410 to FL390 eliminates 100% of contrail EF while reducing $\mathrm{CO_2}$ by **0.47%** (12,842.5 → 12,781.7 kg).

On real Winter GFS (15 January 2026 12Z), SAC waypoints occur on northern legs at FL370 (10–12/59) and FL380 (19/59), but dry winter jet conditions ($\mathrm{RH}_{i,\max} \le 28\%$) prevent persistence ($\mathrm{EF} = 0\text{ J}$).

![ERA5 and Diurnal](figures/fig2_era5_diurnal_sensitivity.png)

### 3.4 Multi-Corridor Diurnal Switching & Seasonal Pareto Trade-Offs
Under Moist (1.5×) parametric conditions with astronomic TOA radiation ($n=252$ runs), **FL290** produces $\mathrm{EF}=0\text{ J}$ across all 36 runs (mean SAC 0.88%), while FL350 exhibits sharp diurnal sign-reversal:
- **Delhi–Mumbai FL350:** Dawn (06:30 IST) **$-4.86\times 10^{14}\text{ J}$** vs. Dusk (17:30 IST) **$+7.83\times 10^{14}\text{ J}$** (diurnal mean $+3.56\times 10^{14}\text{ J}$).
- **Bengaluru–Delhi FL350:** Dawn **$-3.64\times 10^{14}\text{ J}$** vs. Dusk **$+7.03\times 10^{14}\text{ J}$**.
- **Chennai–Kolkata FL350:** Dawn **$-1.18\times 10^{13}\text{ J}$** vs. Dusk **$+2.92\times 10^{13}\text{ J}$** (95% lower diurnal-mean forcing than Delhi–Mumbai).

![Corridor Pareto](figures/fig3_corridor_pareto_seasonal.png)

### 3.5 Non-Circular ML Benchmarks

#### Benchmark 1: 6h-Ahead Real ERA5 Forecasting (`12Z→18Z` Held-Out Test, $n=12,095$)
| Task | Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|---|---|---|
| ISSR 6h | Persistence Baseline ($t$) | 0.4714 | 0.5697 | 0.5159 | 0.3252 | 0.7364 | 0.1155 | 0.0748 |
| ISSR 6h | Logistic Regression | 0.4145 | 0.6928 | 0.5187 | 0.5200 | 0.8626 | 0.1093 | 0.1105 |
| ISSR 6h | Random Forest | 0.5655 | 0.4661 | 0.5110 | 0.5618 | 0.8895 | 0.0819 | **0.0255** |
| ISSR 6h | GBC | 0.5498 | 0.5025 | 0.5251 | 0.5178 | 0.8823 | 0.0860 | 0.0329 |
| ISSR 6h | HGBC | 0.5954 | 0.5000 | 0.5435 | 0.5456 | 0.8839 | 0.0828 | 0.0400 |
| ISSR 6h | MLP (64-32) | **0.7633** | 0.4680 | **0.5802** | **0.6610** | 0.8841 | 0.0771 | 0.0689 |
| ISSR 6h | **Physics-Guided Hybrid** | 0.5831 | 0.5377 | 0.5595 | 0.5863 | **0.9060** | **0.0760** | 0.0261 |
| PCZ 6h | Persistence Baseline ($t$) | 0.4326 | **0.5823** | 0.4964 | 0.2846 | 0.7587 | 0.0760 | 0.0560 |
| PCZ 6h | Logistic Regression | 0.3548 | 0.5411 | 0.4286 | 0.3709 | 0.8955 | 0.0752 | 0.0695 |
| PCZ 6h | Random Forest | 0.4863 | 0.4314 | 0.4572 | 0.4971 | 0.9247 | 0.0547 | 0.0267 |
| PCZ 6h | GBC | 0.5230 | 0.4684 | 0.4942 | 0.4717 | 0.9245 | 0.0537 | **0.0195** |
| PCZ 6h | HGBC | 0.5258 | 0.4293 | 0.4727 | 0.4698 | 0.9220 | 0.0571 | 0.0373 |
| PCZ 6h | MLP (64-32) | **0.8750** | 0.0591 | 0.1107 | 0.5475 | 0.9084 | 0.0715 | 0.0728 |
| PCZ 6h | **Physics-Guided Hybrid** | 0.5647 | 0.4694 | **0.5127** | **0.5692** | **0.9374** | **0.0478** | 0.0218 |

#### Benchmark 2: Fast CoCiP EF Surrogate (5-Fold OOF, $n=418$)
| Model | Cls F1 | Cls PR-AUC | Cls ROC-AUC | Cls ECE ↓ | Reg MAE ($10^{14}$ J) | Reg RMSE ($10^{14}$ J) | Reg $R^2$ | ms/flt |
|---|---|---|---|---|---|---|---|---|
| SAC-Only Heuristic | 0.5651 | 0.3938 | 0.7079 | 0.3337 | — | — | — | 0.065 |
| Linear / Ridge | 0.7368 | 0.8254 | 0.9470 | 0.0563 | 2.908 | 4.896 | 0.3914 | 0.111 |
| Random Forest | **0.9617** | 0.9918 | 0.9967 | 0.0280 | **0.515** | 1.608 | 0.9343 | 4.812 |
| Gradient Boosting | 0.9528 | **0.9951** | **0.9981** | **0.0173** | 0.516 | 1.545 | 0.9394 | 3.281 |
| HistGradBoost | 0.9483 | 0.9921 | 0.9973 | 0.0198 | 0.838 | 2.187 | 0.8786 | 5.582 |
| MLP (64-32) | 0.9432 | 0.9889 | 0.9953 | 0.0204 | 0.588 | **1.377** | **0.9518** | 11.120 |
| Physics Hybrid | 0.9478 | 0.9938 | 0.9974 | 0.0250 | 0.585 | 1.851 | 0.9130 | 14.443 |

![ML Benchmarks](figures/fig4_ml_benchmarks.png)

---

## 4. Discussion, Limitations, and Conclusions

1. **Why Mid-Latitude Rules Fail in Monsoon India:** Real ERA5 (+17.18 K at 250 hPa) renders FL310–FL400 contrail-free; avoiding FL410 requires only a step-down to FL390 (−100% EF, −0.47% CO₂), not a costly descent to FL290.
2. **Diurnal Dispatch Selection:** Dawn flights often generate cooling contrails; avoidance interventions should prioritize dusk/night departures.
3. **Honest Limitations:** Real NWP validation covers one ERA5 monsoon day (1 Aug 2026) and one GFS winter forecast (15 Jan 2026 12Z) cached locally due to network SSL constraints; live OpenSky ADS-B bulk tracks and labeled Himawari-9 contrail masks (`ml/contrail_unet.py`, `ml/humidity_correction.py`) remain future extensions and are excluded from experimental claims.
4. **Conclusion:** Combining audited CoCiP physics, real Indian NWP profiling, astronomic diurnal radiation, and millisecond-scale ML surrogates provides a rigorous foundation for climate-aware flight planning in South Asian airspace.
