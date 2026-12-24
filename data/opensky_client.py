"""
OpenSky Network client.

Live data: free, no registration, OAuth2 client-credentials flow.
Historical bulk data: free, requires an approved research application
(https://opensky-network.org/my-opensky/request-data) - grant access is
based on academic/research justification, no payment involved.

This wraps `pyopensky`, the official Python client, rather than hand-rolling
HTTP calls, so token refresh and Trino auth are handled for us.

NOTE: REST() and Trino() are instantiated lazily (inside each function) so
that importing this module on restricted/corporate networks with SSL
inspection does not fail at import time.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests

from config import CORRIDORS, DATA_DIR, IndianCorridor, get_ca_bundle_path

_ca_bundle = get_ca_bundle_path()
if _ca_bundle:
    os.environ.setdefault("CURL_CA_BUNDLE", _ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_bundle)
    os.environ.setdefault("SSL_CERT_FILE", _ca_bundle)

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def _fetch_states_rest_direct(corridor: IndianCorridor) -> pd.DataFrame:
    """Fallback direct OpenSky REST /api/states/all call verified with OS CA bundle."""
    min_lon, min_lat, max_lon, max_lat = corridor.bbox
    url = "https://opensky-network.org/api/states/all"
    params = {
        "lamin": min_lat,
        "lomin": min_lon,
        "lamax": max_lat,
        "lomax": max_lon,
    }
    ca = get_ca_bundle_path()
    resp = requests.get(url, params=params, verify=ca if ca else True, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    states = payload.get("states") or []
    if not states:
        return pd.DataFrame()

    cols = [
        "icao24", "callsign", "origin_country", "time_position", "last_contact",
        "longitude", "latitude", "baro_altitude", "on_ground", "velocity",
        "true_track", "vertical_rate", "sensors", "geo_altitude", "squawk",
        "spi", "position_source",
    ]
    rows = [s[:17] for s in states]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(payload.get("time"), unit="s", utc=True)
    df["corridor"] = corridor.name
    return df


def fetch_live_states_over_corridor(corridor: IndianCorridor) -> pd.DataFrame:
    """Pull current ADS-B state vectors within a corridor bounding box.

    Uses pyopensky REST first, falling back to OpenSky's public REST states
    endpoint if OAuth2/token issues arise.
    """
    try:
        from pyopensky.rest import REST
        rest = REST()
        min_lon, min_lat, max_lon, max_lat = corridor.bbox
        df = rest.states(bounds=(min_lon, min_lat, max_lon, max_lat))
        if df is not None and not df.empty:
            df["corridor"] = corridor.name
            return df
    except Exception as e:
        print(f"[opensky_client] pyopensky REST failed ({e}), trying direct REST...")

    try:
        return _fetch_states_rest_direct(corridor)
    except Exception as e:
        print(f"[opensky_client] live fetch failed: {e}")
        return pd.DataFrame()


def clean_aircraft_states(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns, drop invalid/on-ground states, deduplicate, and compute altitude_ft."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    rename_map = {}
    if "lat" in out.columns and "latitude" not in out.columns:
        rename_map["lat"] = "latitude"
    if "lon" in out.columns and "longitude" not in out.columns:
        rename_map["lon"] = "longitude"
    if "geoaltitude" in out.columns and "geo_altitude" not in out.columns:
        rename_map["geoaltitude"] = "geo_altitude"
    if "baroaltitude" in out.columns and "baro_altitude" not in out.columns:
        rename_map["baroaltitude"] = "baro_altitude"
    if "groundspeed" in out.columns and "velocity" not in out.columns:
        rename_map["groundspeed"] = "velocity"
    if rename_map:
        out = out.rename(columns=rename_map)

    if "callsign" in out.columns:
        out["callsign"] = out["callsign"].astype(str).str.strip()
        out.loc[out["callsign"].isin(["", "None", "nan"]), "callsign"] = pd.NA

    # Prefer geometric altitude, fall back to barometric altitude without inventing zeros
    geo_alt = pd.to_numeric(out["geo_altitude"], errors="coerce") if "geo_altitude" in out.columns else pd.Series(np.nan, index=out.index)
    baro_alt = pd.to_numeric(out["baro_altitude"], errors="coerce") if "baro_altitude" in out.columns else pd.Series(np.nan, index=out.index)
    out["altitude_m"] = geo_alt.fillna(baro_alt)
    out["altitude_ft"] = out["altitude_m"] / 0.3048

    out["latitude"] = pd.to_numeric(out.get("latitude"), errors="coerce")
    out["longitude"] = pd.to_numeric(out.get("longitude"), errors="coerce")
    if "velocity" in out.columns:
        out["velocity_m_s"] = pd.to_numeric(out["velocity"], errors="coerce")

    if "timestamp" in out.columns:
        out["time"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce").dt.tz_localize(None)
    elif "last_contact" in out.columns:
        out["time"] = pd.to_datetime(pd.to_numeric(out["last_contact"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
    else:
        out["time"] = pd.Timestamp.utcnow().tz_localize(None)

    if "on_ground" in out.columns:
        out = out[out["on_ground"] != True]

    out = out.dropna(subset=["latitude", "longitude", "altitude_m"])
    out = out[(out["altitude_m"] > 0) & (out["altitude_m"] < 20000)]

    dedup_cols = [c for c in ["icao24", "time"] if c in out.columns]
    if dedup_cols:
        out = out.drop_duplicates(subset=dedup_cols)

    return out.reset_index(drop=True)


def collect_and_save_corridor_trajectories(
    corridors: list[IndianCorridor] | None = None,
    save_path: str | None = None,
) -> pd.DataFrame:
    """Fetch live ADS-B states across configured corridors, clean them, and save CSV."""
    targets = corridors or CORRIDORS
    frames = []
    for c in targets:
        raw = fetch_live_states_over_corridor(c)
        if not raw.empty:
            frames.append(raw)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    cleaned = clean_aircraft_states(combined)
    cleaned["retrieved_utc"] = datetime.now(timezone.utc).isoformat()

    out_path = save_path or os.path.join(PROCESSED_DIR, "clean_live_trajectories.csv")
    cleaned.to_csv(out_path, index=False)
    return cleaned


def fetch_historical_trajectories(
    corridor: IndianCorridor,
    start: str,
    stop: str,
) -> pd.DataFrame:
    """Pull historical state vectors for a corridor over [start, stop).

    Requires Trino research access. `start`/`stop` are ISO datetime strings,
    e.g. "2026-01-01 00:00:00".

    Keep date ranges short (a few days at a time) - this is the free-tier
    discipline discussed in the project plan: pull per-corridor, per-week,
    not "all of Indian airspace, all year" in one query.
    """
    try:
        from pyopensky.trino import Trino
        trino = Trino()
        min_lon, min_lat, max_lon, max_lat = corridor.bbox
        df = trino.history(
            start=start,
            stop=stop,
            bounds=(min_lon, min_lat, max_lon, max_lat),
        )
        if df is None or df.empty:
            return pd.DataFrame()
        df["corridor"] = corridor.name
        return df
    except Exception as e:
        print(f"[opensky_client] historical fetch failed: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    # Quick manual check: live snapshot over the Delhi-Mumbai corridor.
    # Requires OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET in .env
    corridor = CORRIDORS[0]
    live = fetch_live_states_over_corridor(corridor)
    print(f"{len(live)} live aircraft currently in the {corridor.name} bbox")
    print(live.head())
