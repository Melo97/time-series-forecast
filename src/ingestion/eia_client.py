"""
EIA API ingestion client — Bronze layer.

Fetches hourly electricity demand data from the EIA v2 API for configured
regions and saves raw JSON responses to data/raw/eia/.

Incremental: each run only fetches hours not yet present in raw storage.
Paginated: handles the 5000-row API limit transparently.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

API_KEY: str = os.getenv("API_KEY", "")
EIA_START_DATE: str = os.getenv("EIA_START_DATE", "2018-01-01")
EIA_REGIONS: list[str] = os.getenv("EIA_REGIONS", "ERCO").split(",")

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "eia" # moves from current path to raw (bronze) layer
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
PAGE_SIZE = 5000
MAX_RETRIES = 5
BACKOFF_BASE = 2  # seconds — doubles on each retry

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _get_latest_timestamp(region: str) -> str:
    """
    Takes the latest period of data ingested.

    Scan existing raw files for *region* and return the latest period string
    found (e.g. '2024-03-07T23'). Falls back to EIA_START_DATE if none exist.

    Raw files contain records with a 'period' field like '2024-03-07T23'.
    We parse all of them to find the maximum so the next run starts from there.
    """

    existing_files = sorted(RAW_DIR.glob(f"eia_{region}_D_*.json"))
    if not existing_files:
        log.info(f"[{region}] No existing raw files — starting from {EIA_START_DATE}")
        return f"{EIA_START_DATE}T00"

    latest: str = ""
    for filepath in existing_files:
        with open(filepath, "r", encoding='utf-8') as fh:
            try:
                payload = json.load(fh)
                records = payload.get("response", {}).get("data", [])
                
                # iterates over list of dictionaries
                for rec in records:
                    period = rec.get("period", "")
                    if period > latest:
                        latest = period
            except (json.JSONDecodeError, KeyError):
                log.warning(f"Could not parse {filepath.name}, skipping")

    if not latest:
        return f"{EIA_START_DATE}T00"

    log.info(f"[{region}] Latest stored period: {latest} — fetching from next hour")
    return latest


def _fetch_page(region: str, start: str, end: str, offset: int) -> dict:
    """
    Fetch a single page from the EIA v2 API with retry + exponential backoff.

    Parameters
    ----------
    region : str
        EIA respondent code, e.g. 'ERCO' (ERCOT) or 'CISO' (CAISO).
    start : str
        Start period in 'YYYY-MM-DDTHH' format.
    end : str
        End period in 'YYYY-MM-DDTHH' format.
    offset : int
        Row offset for pagination.

    Returns
    -------
    dict
        Parsed JSON response from the API.

    Raises
    ------
    RuntimeError
        If all retries are exhausted.
    """
    params = {
        "api_key": API_KEY,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": region,
        "facets[type][]": "D",
        "start": start,
        "end": end,
        "length": PAGE_SIZE,
        "offset": offset,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=30)

            if response.status_code == 429:
                wait = BACKOFF_BASE ** attempt
                log.warning(f"Rate limited (429). Waiting {wait}s before retry {attempt}/{MAX_RETRIES}")
                time.sleep(wait)
                continue

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as exc:
            wait = BACKOFF_BASE ** attempt
            log.warning(f"Request failed (attempt {attempt}/{MAX_RETRIES}): {exc}. Retrying in {wait}s")
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"All {MAX_RETRIES} retries exhausted for {region}") from exc
            time.sleep(wait)

    raise RuntimeError("Unreachable")


def _save_raw(region: str, all_records: list[dict], run_ts: str) -> Path:
    """
    Persist a list of records as a single JSON file in data/raw/eia/.

    File name format: eia_{REGION}_D_{YYYYMMDD_.HHMMSS}json
    The top-level structure wraps records the same way the EIA API does,
    so downstream consumers always deal with the same schema.
    """
    filename = RAW_DIR / f"eia_{region}_D_{run_ts}.json"
    payload = {
        "ingestion_ts": run_ts,
        "region": region,
        "record_count": len(all_records),
        "response": {"data": all_records},
    }
    with open(filename, "w") as fh:
        json.dump(payload, fh, indent=2)
    log.info(f"[{region}] Saved {len(all_records)} records → {filename.name}")
    return filename


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def fetch_region(region: str) -> Path | None:
    """
    Incrementally fetch all new hourly demand records for *region* and
    persist them as a raw JSON file.

    Returns the path of the saved file, or None if no new data was found.
    """
    if not API_KEY:
        raise EnvironmentError("API_KEY is not set. Check your .env file.")

    # Determine time window
    start = _get_latest_timestamp(region)
    end = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")

    if start >= end:
        log.info(f"[{region}] Already up to date (latest: {start}). Nothing to fetch.")
        return None

    log.info(f"[{region}] Fetching demand from {start} to {end}")

    all_records: list[dict] = []
    offset = 0

    while True:
        log.info(f"[{region}] Requesting page offset={offset}")
        payload = _fetch_page(region, start, end, offset)

        records = payload.get("response", {}).get("data", [])
        total = payload.get("response", {}).get("total", 0)

        if not records:
            log.info(f"[{region}] No records returned at offset={offset}. Done.")
            break

        all_records.extend(records)
        log.info(f"[{region}] Collected {len(all_records)}/{total} records so far")

        if len(all_records) >= int(total):
            break

        offset += PAGE_SIZE

    if not all_records:
        log.info(f"[{region}] No new data found for the requested window.")
        return None

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return _save_raw(region, all_records, run_ts)


def run_ingestion() -> None:
    """Entry point: fetch all configured regions sequentially."""
    log.info(f"Starting EIA ingestion for regions: {EIA_REGIONS}")
    for region in EIA_REGIONS:
        region = region.strip()
        try:
            result = fetch_region(region)
            if result:
                log.info(f"[{region}] Ingestion complete → {result}")
            else:
                log.info(f"[{region}] Ingestion skipped (no new data)")
        except Exception as exc:
            log.error(f"[{region}] Ingestion failed: {exc}")
            raise


if __name__ == "__main__":
    run_ingestion()
