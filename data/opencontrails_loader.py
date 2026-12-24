"""
Loader for the OpenContrails benchmark dataset - the reputable, peer-reviewed
source (Ng et al., "OpenContrails: Benchmarking Contrail Detection on
GOES-16 ABI", arXiv:2304.02122, IEEE TGRS 2023), hosted directly by Google
Research on the public GCS bucket `gs://goes_contrails_dataset`.

Deliberately NOT the Kaggle competition mirror ("Google Research - Identify
Contrails to Reduce Global Warming") - same underlying labels, but this
pulls from the original citable benchmark release instead.

This dataset covers GOES-16 (Americas). We use it for two things:
  1. Sanity-checking / benchmarking our detection model against the
     published baseline before touching Himawari-9 data at all.
  2. As the pretraining source for transfer learning onto Himawari-9
     imagery over Indian airspace, which has no labeled benchmark yet -
     that transfer step is the actual novel contribution.
"""
from __future__ import annotations

import os
from google.cloud import storage
from google.cloud.storage import Client as GCSClient

from config import OPENCONTRAILS_GCS_BUCKET, DATA_DIR

LOCAL_SUBDIR = os.path.join(DATA_DIR, "opencontrails")


def _anonymous_client() -> GCSClient:
    """The bucket is public; anonymous read access works without any
    Google Cloud billing account or credentials."""
    return storage.Client.create_anonymous_client()


def list_available_records(prefix: str = "", limit: int = 20) -> list[str]:
    client = _anonymous_client()
    bucket = client.bucket(OPENCONTRAILS_GCS_BUCKET)
    blobs = client.list_blobs(bucket, prefix=prefix, max_results=limit)
    return [b.name for b in blobs]


def download_records(blob_names: list[str]) -> list[str]:
    """Download a specific set of records (don't pull the whole bucket -
    it's large; use list_available_records + your own filtering first)."""
    os.makedirs(LOCAL_SUBDIR, exist_ok=True)
    client = _anonymous_client()
    bucket = client.bucket(OPENCONTRAILS_GCS_BUCKET)
    local_paths = []
    for name in blob_names:
        blob = bucket.blob(name)
        local_path = os.path.join(LOCAL_SUBDIR, name.replace("/", "__"))
        blob.download_to_filename(local_path)
        local_paths.append(local_path)
    return local_paths


if __name__ == "__main__":
    records = list_available_records(limit=10)
    print("Sample records in the official OpenContrails bucket:")
    for r in records:
        print(" -", r)
