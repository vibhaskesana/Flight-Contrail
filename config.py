"""
Central configuration for the contrail climate-impact project.

Everything here points at free, non-commercial data sources:
  - OpenSky Network (ADS-B trajectories)             - free, no paid tier
  - ERA5 reanalysis via Copernicus CDS                - free, registration only
  - NOAA GFS forecast (AWS Open Data)                 - free, no auth
  - Himawari-9 AHI imagery (NOAA AWS Open Data)        - free, no auth
  - OpenContrails benchmark (Google Research, GCS)     - free, public bucket
    official paper: Ng et al., "OpenContrails: Benchmarking Contrail
    Detection on GOES-16 ABI", arXiv:2304.02122 (IEEE TGRS 2023)
    data: gs://goes_contrails_dataset  (NOT the Kaggle mirror)
"""
import os
import ssl
import tempfile
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def get_ca_bundle_path() -> str | None:
    """Return a PEM CA bundle path containing Windows ROOT + CA certificates.

    On corporate/campus networks with custom root certificates, Python's
    bundled certifi store can fail TLS verification even when Windows trusts
    the certificate. Exporting the OS trust store lets `requests` verify TLS
    properly without disabling certificate checks.
    """
    existing = os.getenv("SSL_CERT_FILE") or os.getenv("REQUESTS_CA_BUNDLE")
    if existing and os.path.exists(existing):
        return existing

    cache_path = os.path.join(os.path.dirname(__file__), "local_data", "windows_ca_bundle.pem")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1024:
        return cache_path

    if hasattr(ssl, "enum_certificates"):
        certs: list[str] = []
        for store in ("ROOT", "CA"):
            try:
                for cert, enc, _ in ssl.enum_certificates(store):
                    if enc == "x509_asn":
                        certs.append(ssl.DER_cert_to_PEM_cert(cert))
            except Exception:
                continue
        if certs:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write("\n".join(certs))
            return cache_path
    return None


@dataclass
class IndianCorridor:
    name: str
    origin_icao: str
    dest_icao: str
    bbox: tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)


# Starter set of Indian domestic corridors for the MVP scope (Phase 3-4).
# Add more once the pipeline is validated on these.
CORRIDORS: list[IndianCorridor] = [
    IndianCorridor("Delhi-Mumbai", "VIDP", "VABB", (68.0, 15.0, 78.0, 29.5)),
    IndianCorridor("Bengaluru-Delhi", "VOBL", "VIDP", (75.5, 12.5, 78.5, 29.5)),
    IndianCorridor("Chennai-Kolkata", "VOMM", "VECC", (80.0, 12.5, 89.0, 23.0)),
]

OPENSKY = {
    "client_id": os.getenv("OPENSKY_CLIENT_ID"),
    "client_secret": os.getenv("OPENSKY_CLIENT_SECRET"),
    "trino_username": os.getenv("OPENSKY_TRINO_USERNAME"),
}

CDS = {
    "url": os.getenv("CDS_API_URL", "https://cds.climate.copernicus.eu/api"),
    "key": os.getenv("CDS_API_KEY"),
}

OPENCONTRAILS_GCS_BUCKET = "goes_contrails_dataset"  # public, official Google Research bucket

PRESSURE_LEVELS_HPA = [350, 300, 250, 225, 200, 175, 150]  # covers FL270–FL460 (~27k–46k ft)

DATA_DIR = os.path.join(os.path.dirname(__file__), "local_data")
os.makedirs(DATA_DIR, exist_ok=True)
