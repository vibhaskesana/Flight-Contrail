# Project Documentation
## An Open, India-Specific Contrail Climate-Impact & Avoidance-Advisory System

**Author:** Chunduri Sai Kaushik, Kesana Vibhas
**Status:** Repo scaffolded and offline components verified (see §8); full physics/ML pipeline pending real data access approval

---

## 1. Abstract

Condensation trails (contrails) from aircraft are estimated to contribute as much — or more — to aviation's climate warming as its CO2 emissions, yet no public tool lets anyone see a flight's actual contrail/climate footprint, and no published study covers Indian airspace at all. This project builds an open, free, per-flight contrail and CO2 climate-impact estimator for Indian domestic air corridors, combining ADS-B trajectory data, the peer-reviewed CoCiP physics model, satellite contrail detection transfer-learned onto an unstudied geography, and an ML humidity bias-correction layer addressing the field's known limiting factor. Every data source and tool used is free and non-commercial.

## 2. Problem Statement

Existing consumer flight-tracking platforms (Flightradar24, FlightAware, ADS-B Exchange, RadarBox, Plane Finder) are visualization layers over ADS-B feeds — they show where a plane is, not what climate impact it is having. Meanwhile:

- Aviation's non-CO2 effects, dominated by contrail cirrus, are estimated to contribute roughly two-thirds of aviation's total effective radiative forcing, with contrail cirrus alone contributing more than half (Lee et al., 2021; Teoh et al., 2024).
- Operational contrail-avoidance trials (American Airlines/Google Research, Alaska Airlines, Delta/MIT, EUROCONTROL, Amelia/Thales, SATAVIA) exist only for North Atlantic, US, and European airspace.
- No published contrail-climate study exists for Indian domestic aviation, despite India being one of the world's fastest-growing aviation markets.
- Every published satellite contrail-detection model (the OpenContrails baseline, SegX-Net, MFcontrail) is trained and validated exclusively on GOES-16 imagery (the Americas) — none have been tested on Himawari-9 imagery, which covers South/Southeast Asia including India.
- The literature explicitly identifies the reanalysis weather humidity field as the limiting factor in contrail persistence forecasting (Wang et al., 2025; Wolf et al., 2025), with ERA5 humidity showing measurable, correctable bias against real aircraft measurements.

## 3. Objective

Build the first open, India-specific system that:
1. Estimates per-flight CO2 and contrail-driven radiative forcing for Indian domestic corridors using free ADS-B + reanalysis/forecast weather + the CoCiP physics model.
2. Detects contrails in Himawari-9 satellite imagery over India by transfer-learning a model pretrained on the official OpenContrails (GOES-16) benchmark — a geography with no existing published detection benchmark.
3. Corrects the ERA5/GFS humidity field with a lightweight learned model, addressing the specific, literature-documented bottleneck in contrail forecast accuracy.
4. Surfaces the result as a queryable API and route-advisory tool suggesting lower-climate-impact altitude bands for a given corridor.

## 4. Why This Is Novel (Gap Analysis)

| Existing work | What it covers | What it doesn't cover |
|---|---|---|
| Flightradar24 / FlightAware / ADS-B Exchange | Live position, status | No climate/contrail information at all |
| American Airlines–Google Research operational trial; Alaska, Delta/MIT, EUROCONTROL, Amelia/Thales, SATAVIA trials | Real-world contrail avoidance, North Atlantic/US/Europe | No Indian or South Asian airspace; not public-facing tools |
| OpenContrails, SegX-Net, MFcontrail detection models | GOES-16 (Americas) satellite detection | Never applied to Himawari-9 / Indian airspace |
| `pycontrails`/CoCiP | Open physics model, global | A research library, not a consumer-facing product; doesn't include the humidity-correction or India-specific validation this project adds |
| Wang et al. 2025 / Wolf et al. 2025 humidity correction | ERA5 bias correction using IAGOS, North Atlantic/Europe | No IAGOS coverage over India; this project uses a weak-supervision approach via satellite detections instead |

**This project's unique contribution:** the first system combining (a) an India-specific satellite contrail dataset built via transfer learning onto an unstudied geography, (b) a public, queryable per-flight climate score (not just a research paper), and (c) an ML humidity-correction layer adapted to a region and monsoon-influenced humidity regime that has no prior published contrail-climate work.

## 5. System Architecture

```
 ┌────────────────────────────────────────────┐
 │  1. Data Sources                            │
 │  OpenSky (ADS-B) + ERA5/GFS + Himawari-9    │
 └───────────────────┬──────────────────────────┘
                      ▼
 ┌────────────────────────────────────────────┐
 │  2. Physics Engine                          │
 │  pycontrails CoCiP + OpenAP fuel/CO2        │
 └───────────────────┬──────────────────────────┘
                      ▼
 ┌────────────────────────────────────────────┐
 │  3. ML Correction + Detection               │
 │  Humidity bias-correction MLP               │
 │  Contrail U-Net (OpenContrails → Himawari-9)│
 └───────────────────┬──────────────────────────┘
                      ▼
 ┌────────────────────────────────────────────┐
 │  4. Flight ↔ Contrail Attribution           │
 │  Match satellite detections to trajectories │
 └───────────────────┬──────────────────────────┘
                      ▼
 ┌────────────────────────────────────────────┐
 │  5. Product Layer                           │
 │  FastAPI + climate score + route advisory   │
 └──────────────────────────────────────────────┘
```

(Rendered diagram version was shown inline in the project chat.)

## 6. Methodology by Module

**6.1 Data ingestion** — `data/opensky_client.py`, `data/weather_era5.py`, `data/weather_gfs.py`, `data/opencontrails_loader.py`. Pulls trajectories, reanalysis/forecast meteorology, and the official benchmark dataset, scoped per-corridor to stay within each service's free-tier fair-use limits.

**6.2 Physics engine** — `physics/cocip_runner.py`. Constructs a `pycontrails.Flight` from a trajectory, runs the Schmidt-Appleman formation criterion and CoCiP persistence/radiative-forcing simulation (Schumann, 2012), and estimates fuel burn/CO2 via OpenAP (Sun, Hoekstra & Ellerbroek, 2020). This reproduces the published baseline methodology.

**6.3 ML humidity correction** — `ml/humidity_correction.py`. A small MLP correcting ERA5/GFS relative-humidity-over-ice fields before they drive CoCiP, following the approach validated by Wang et al. (2025) and Wolf et al. (2025) — but where those studies use IAGOS in-situ measurements (available only over the North Atlantic/Europe), this project trains against weak labels derived from satellite-detected contrail persistence over Indian corridors, since no IAGOS coverage exists there.

**6.4 Satellite contrail detection** — `ml/contrail_unet.py`. A compact U-Net, pretrained/validated against the official OpenContrails GOES-16 benchmark (Ng et al., 2023), then fine-tuned on a small hand-labeled Himawari-9 dataset built for 2–3 Indian corridors — the project's core transfer-learning contribution.

**6.5 Attribution** — matches satellite-detected contrail segments to ADS-B trajectories by forward-advection, following the approach demonstrated by recent flight-attribution work (GVCCS: Contrail-to-Flight Attribution Using Ground Visible Cameras and Flight Surveillance Data, 2025).

**6.6 Product layer** — `api/main.py`. FastAPI service exposing corridor lookups and a per-flight climate score; the route-advisory feature evaluates alternate cruise altitude bands the way OpenAP.TOP-style trajectory optimizers do (Sun, 2022), scoped to a lightweight, corridor-specific search rather than full-scale fleet optimization.

## 7. Data Sources & Tools (all free / non-commercial)

| Source | Type | Access |
|---|---|---|
| OpenSky Network | ADS-B trajectories | Free; live API needs no registration, historical Trino access needs a free research application |
| ERA5 (Copernicus CDS) | Reanalysis weather | Free, registration only |
| NOAA GFS (AWS Open Data) | Forecast weather | Free, no auth |
| Himawari-9 AHI (NOAA AWS Open Data) | Satellite imagery | Free, no auth |
| OpenContrails benchmark | Labeled satellite contrail dataset | Free, public GCS bucket (`gs://goes_contrails_dataset`), official Google Research release — **not** the Kaggle competition mirror |
| `pycontrails` | CoCiP physics model | Open source (DLR / Imperial College London / Breakthrough Energy) |
| `OpenAP` | Aircraft performance / fuel | Open source (TU Delft) |

## 8. Verification Status

Components verified running in a local environment as of this writing:
- Synthetic `Flight` object construction and OpenAP fuel/CO2 estimation — **verified working**
- Humidity bias-correction MLP — **verified training and converging**
- Contrail U-Net — **verified forward pass, correct output shape**
- `MetDataset` construction for CoCiP inputs — **verified working** for the temperature/humidity/wind fields
- Full CoCiP physics run — **requires pycontrails' own `pycontrails.datalib.ecmwf.ERA5` loader** (documented in README §5) rather than hand-built meteorology, because CoCiP depends on internally-derived fields (e.g. cirrus optical depth) that loader computes automatically. Not yet run against real data pending CDS credential approval.

## 9. Limitations & Threats to Validity

- No IAGOS-equivalent in-situ humidity ground truth exists for Indian airspace; the humidity-correction model relies on weaker, satellite-derived supervision rather than direct aircraft measurement, which the North Atlantic studies have.
- Himawari-9's 10-minute revisit and spatial resolution are coarser than some GOES-16 ABI bands used in the original OpenContrails work; detection accuracy after transfer learning should be reported honestly against this baseline, not assumed equal.
- Free-tier data-pull limits (OpenSky credits, CDS queue fairness) cap the corridor/time-range scope achievable without cost — the project is deliberately scoped to 2–3 corridors rather than all of Indian airspace.

## 10. Future Work

- Extend from reanalysis (after-the-fact) to GFS-forecast-driven scoring so the tool is usable for pre-departure flight planning, not just historical analysis.
- Add a proper multi-day trajectory-alternative optimizer (in the spirit of OpenAP.TOP) once the physics/ML layers are validated.
- Publish the Himawari-9 Indian-corridor labeled dataset itself as an open contribution, parallel to what OpenContrails did for GOES-16.

## 11. References

1. Lee, D. S., Fahey, D. W., Skowron, A., et al. (2021). The contribution of global aviation to anthropogenic climate forcing for 2000 to 2018. *Atmospheric Environment*, 244, 117834. https://doi.org/10.1016/j.atmosenv.2020.117834
2. Teoh, R., Engberg, Z., Schumann, U., Voigt, C., Shapiro, M., Rohs, S., & Stettler, M. E. J. (2024). Global aviation contrail climate effects from 2019 to 2021. *Atmospheric Chemistry and Physics*, 24, 6071–6093. https://doi.org/10.5194/acp-24-6071-2024
3. Schumann, U. (2012). A contrail cirrus prediction model. *Geoscientific Model Development*, 5(3), 543–580. https://doi.org/10.5194/gmd-5-543-2012
4. Ng, J. Y.-H., et al. (2023). OpenContrails: Benchmarking Contrail Detection on GOES-16 ABI. *arXiv:2304.02122* (also published in *IEEE Transactions on Geoscience and Remote Sensing*, 2023). https://arxiv.org/abs/2304.02122
5. Sun, J., Hoekstra, J. M., & Ellerbroek, J. (2020). OpenAP: An open-source aircraft performance model for air transportation studies and simulations. *Aerospace*, 7(8), 104. https://doi.org/10.3390/aerospace7080104
6. Sun, J. (2022). OpenAP.TOP: Open flight trajectory optimization for air transport and sustainability research. *Aerospace*, 9(7), 383. https://doi.org/10.3390/aerospace9070383
7. Wang, Z., Bugliaro, L., Gierens, K., Hegglin, M. I., Rohs, S., Petzold, A., Kaufmann, S., & Voigt, C. (2025). Machine learning for improvement of upper-tropospheric relative humidity in ERA5 weather model data. *Atmospheric Chemistry and Physics*, 25, 2845–2864. https://doi.org/10.5194/acp-25-2845-2025
8. Wolf, K., et al. (2025). Correction of ERA5 temperature and relative humidity biases by bivariate quantile mapping for contrail formation analysis. *Atmospheric Chemistry and Physics* (2025). https://acp.copernicus.org/articles/25/157/2025/
9. Borella, A., Boucher, O., Shine, K. P., Stettler, M., Tanaka, K., Teoh, R., & Bellouin, N. (2024). The importance of an informed choice of CO2-equivalence metrics for contrail avoidance. *Atmospheric Chemistry and Physics*, 24(16), 9401–9417. https://doi.org/10.5194/acp-24-9401-2024
10. Contrail-to-Flight Attribution Using Ground Visible Cameras and Flight Surveillance Data (GVCCS). (2025). *arXiv:2510.16891*. https://arxiv.org/abs/2510.16891
11. OpenSky Network Association. OpenSky Network — free ADS-B research data. https://opensky-network.org
12. Copernicus Climate Change Service. ERA5 hourly data on pressure levels. Copernicus Climate Data Store. https://cds.climate.copernicus.eu
13. `pycontrails`: Python library for aircraft contrail modeling. Breakthrough Energy / DLR / Imperial College London. https://github.com/contrailcirrus/pycontrails
14. American Airlines–Google Research operational contrail-avoidance trial results, reported via Google Research and the RMI-convened Contrail Impact Task Force (2025–2026). https://research.google

---

*This document accompanies the repository `contrail-project/`. See its `README.md` for setup and run instructions.*


---
**Built by Kaushik and Vibhas**
