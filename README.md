# Indian Airspace Contrail Climate Impact System

## ✈️ About The Project
Aviation's non-CO2 effects, dominated by contrail cirrus, are estimated to rival or exceed the warming contribution of its CO2 emissions (Lee et al., 2021). Yet, no public tool shows a flight's actual climate footprint, and no published study covers Indian airspace. 

This project provides **per-flight contrail and CO2 climate-impact scoring for Indian domestic corridors**. It combines live ADS-B flight trajectories, physics-based contrail modeling (CoCiP), and Machine Learning for humidity correction and satellite detection transferred to Himawari-9 imagery.

## 🏗️ Architecture & Modules

The system is built on a modular architecture:
1. **Data Ingestion (`data/`)**: Pulls live/historical ADS-B trajectories (OpenSky), reanalysis/forecast meteorology (ERA5/GFS), and benchmark datasets (OpenContrails).
2. **Physics Engine (`physics/`)**: Constructs trajectories and computes fuel burn / CO2 via OpenAP. Evaluates contrail formation using the Schmidt-Appleman criterion and the CoCiP radiative forcing simulation.
3. **ML Humidity Correction (`ml/`)**: Bias-correction neural network to adjust ERA5/GFS relative humidity fields before driving the CoCiP physics engine.
4. **Satellite Computer Vision (`ml/`)**: Contrail U-Net detection model for Himawari-9 satellite imagery.
5. **Product & API Layer (`api/`, `app.py`)**: A FastAPI backend and Streamlit frontend dashboard for real-time visualization, climate scoring, and route advisory.

## 📊 Datasets & Open Source Tools (All Free)

| Component | Source | Cost |
|---|---|---|
| Flight trajectories | [OpenSky Network](https://opensky-network.org) | Free — live API needs no registration; historical Trino access needs a free research application |
| Reanalysis weather | [ERA5 / Copernicus CDS](https://cds.climate.copernicus.eu) | Free — registration only |
| Forecast weather | NOAA GFS (AWS Open Data) via `herbie-data` | Free — no auth |
| Satellite imagery | Himawari-9 AHI (NOAA AWS Open Data) | Free — no auth |
| Contrail detection benchmark | **OpenContrails** (Ng et al., arXiv:2304.02122, IEEE TGRS 2023) | Free, public GCS bucket (`gs://goes_contrails_dataset`) |
| Physics model | [`pycontrails`](https://github.com/contrailcirrus/pycontrails) | Open source |
| Aircraft performance | [`OpenAP`](https://github.com/junzis/openap) | Open source |

## 🚀 Getting Started

```bash
git clone <your-repo>
cd contrail-project
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

*(For full setup instructions and API Keys, see `DOCUMENTATION.md`)*

## 🖥️ Running the Platform

We have built a comprehensive Streamlit dashboard to explore all facets of the project visually:

```bash
# Start the FastAPI backend
uvicorn api.main:app --reload

# Start the Streamlit Dashboard
streamlit run app.py
```

## 🔮 Future Development Pipeline

- **Pre-flight Planning**: Extend from historical reanalysis to GFS-forecast-driven scoring so the tool is usable for pre-departure route optimization.
- **Trajectory Optimizer**: Add a multi-day trajectory-alternative optimizer (in the spirit of OpenAP.TOP).
- **Dataset Publication**: Publish the Himawari-9 Indian-corridor labeled dataset as an open contribution.

## 📖 References & Full Documentation
For the detailed technical methodology, threats to validity, and full academic bibliography, please refer to the **[DOCUMENTATION.md](DOCUMENTATION.md)** file.

---
**Built by Kaushik and Vibhas**
