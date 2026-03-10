"""
Open-Meteo weather ingestion client — Bronze layer.

Fetches hourly weather data from the Open-Meteo Archive API for the same
regions used in EIA demand data. No API key required.

Incremental: each run only fetches dates not yet present in raw storage.
Chunked: requests are broken into year-long windows to keep files manageable.

Open-Meteo archive API typically lags ~3–5 days behind the current date.
We set end_date to today and let the API return whatever is available.
"""

import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

EIA_START_DATE: str = os.getenv("EIA_START_DATE", "2018-01-01")
EIA_REGIONS: list[str] = os.getenv("EIA_REGIONS", "ERCO").split(",")

# Geographic centroids for each EIA balancing authority region.
# These coordinates are used to pull representative weather for the region.
REGION_COORDS: dict[str, tuple[float, float]] = {
    "ERCO": (31.0, -100.0),   # ERCOT — Texas centroid
    "CISO": (36.7, -119.4),   # CAISO — California centroid
    "MISO": (43.0,  -88.0),   # MISO  — Midwest centroid
    "PJM":  (40.0,  -77.5),   # PJM   — Mid-Atlantic centroid
}

# Weather variables to fetch — chosen for electricity demand modeling.
# temperature_2m and apparent_temperature are the primary demand drivers.
HOURLY_VARS: list[str] = [
    "temperature_2m",        # °C — raw air temp, heating/cooling load
    "apparent_temperature",  # °C — feels-like (humidity + wind adjusted)
    "relative_humidity_2m",  # % — affects cooling efficiency
    "wind_speed_10m",        # km/h — wind chill, also wind-gen context
    "precipitation",         # mm — mild demand dampening effect
    "cloud_cover",           # % — solar irradiance proxy
]

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "weather"
RAW_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MAX_RETRIES = 5
BACKOFF_BASE = 2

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


def _get_latest_date(region: str) -> str:
    """
    Scan existing raw weather files for *region* and return the latest date
    stored (YYYY-MM-DD). Falls back to EIA_START_DATE if no files exist.

    Open-Meteo time values look like '2024-03-07T23:00' — we strip the time
    component and compare date strings, since API calls are date-granular.
    """
    existing_files = sorted(RAW_DIR.glob(f"weather_{region}_*.json"))
    if not existing_files:
        log.info(f"[{region}] No existing weather files — starting from {EIA_START_DATE}")
        return EIA_START_DATE

    latest_date: str = ""
    for filepath in existing_files:
        with open(filepath, "r", encoding="utf-8") as fh:
            try:
                payload = json.load(fh)
                # Open-Meteo stores time as a flat list in payload["hourly"]["time"]
                times = payload.get("hourly", {}).get("time", [])
                if times:
                    # Times are "YYYY-MM-DDTHH:MM" — take the date part only
                    last_date = times[-1][:10]   # "2024-03-07"
                    if last_date > latest_date:
                        latest_date = last_date
            except (json.JSONDecodeError, KeyError, IndexError):
                log.warning(f"Could not parse {filepath.name}, skipping")

    if not latest_date:
        return EIA_START_DATE

    log.info(f"[{region}] Latest stored weather date: {latest_date}")
    return latest_date


def _fetch_chunk(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    region: str,
) -> dict:
    """
    Fetch one chunk of hourly weather data from the Open-Meteo Archive API.

    Unlike EIA, Open-Meteo has no row-level pagination — a single request
    returns all hours in the date range. We chunk by year in the caller to
    keep individual file sizes manageable (~100–200 KB per year).

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates for the region centroid.
    start_date, end_date : str
        Date range in 'YYYY-MM-DD' format.
    region : str
        Region code — used only for log messages.

    Returns
    -------
    dict
        Raw API response JSON.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
        "temperature_unit": "celsius",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=60)

            if response.status_code == 429:
                wait = BACKOFF_BASE ** attempt
                log.warning(f"[{region}] Rate limited (429). Waiting {wait}s (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as exc:
            wait = BACKOFF_BASE ** attempt
            log.warning(f"[{region}] Request failed (attempt {attempt}/{MAX_RETRIES}): {exc}. Retrying in {wait}s")
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"All {MAX_RETRIES} retries exhausted for {region} [{start_date} → {end_date}]") from exc
            time.sleep(wait)

    raise RuntimeError("Unreachable")


def _save_raw(region: str, data: dict, start_date: str, end_date: str, run_ts: str) -> Path:
    """
    Persist one year-chunk of weather data to data/raw/weather/.

    File name: weather_{REGION}_{START}_{END}_{YYYYMMDD_HHMMSS}.json
    We wrap the raw Open-Meteo response in an envelope (same pattern as EIA)
    so downstream code always finds metadata at the top level.
    """
    hours_stored = len(data.get("hourly", {}).get("time", []))
    filename = RAW_DIR / f"weather_{region}_{start_date}_{end_date}_{run_ts}.json"

    payload = {
        "ingestion_ts": run_ts,
        "region": region,
        "start_date": start_date,
        "end_date": end_date,
        "hour_count": hours_stored,
        "hourly_variables": HOURLY_VARS,
        **data,   # merge the full Open-Meteo response (latitude, timezone, hourly, etc.)
    }

    with open(filename, "w", encoding="utf-8") as fh:
        json.dump( payload, fh, indent=2)

    log.info(f"[{region}] Saved {hours_stored} hours ({start_date} → {end_date}) → {filename.name}")
    return filename


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def fetch_region(region: str) -> list[Path]:
    """
    Incrementally fetch all new hourly weather records for *region*,
    chunked into year-long windows, and persist as raw JSON files.

    Returns the list of file paths written (empty if already up to date).
    """
    if region not in REGION_COORDS:
        raise ValueError(f"No coordinates defined for region '{region}'. Add it to REGION_COORDS.")

    lat, lon = REGION_COORDS[region]

    # Determine time window: day after latest stored → today
    latest_stored = _get_latest_date(region)
    start_dt = date.fromisoformat(latest_stored) + timedelta(days=1)
    end_dt = date.today()

    if start_dt > end_dt:
        log.info(f"[{region}] Weather already up to date (latest: {latest_stored}). Nothing to fetch.")
        return []

    log.info(f"[{region}] Fetching weather from {start_dt} to {end_dt} — lat={lat}, lon={lon}")

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    saved_files: list[Path] = []

    # Chunk by year — e.g. 2018-01-01 → 2018-12-31, 2019-01-01 → 2019-12-31, ...
    chunk_start = start_dt
    while chunk_start <= end_dt:
        chunk_end = min(date(chunk_start.year, 12, 31), end_dt)

        log.info(f"[{region}] Requesting chunk {chunk_start} → {chunk_end}")
        data = _fetch_chunk(lat, lon, str(chunk_start), str(chunk_end), region)

        hours = len(data.get("hourly", {}).get("time", []))
        if hours == 0:
            log.warning(f"[{region}] Empty response for chunk {chunk_start} → {chunk_end}, skipping")
        else:
            path = _save_raw(region, data, str(chunk_start), str(chunk_end), run_ts)
            saved_files.append(path)

        # Advance to January 1st of the next year
        chunk_start = date(chunk_start.year + 1, 1, 1)

    return saved_files


def run_ingestion() -> None:
    """Entry point: fetch weather for all configured regions sequentially."""
    log.info(f"Starting Open-Meteo weather ingestion for regions: {EIA_REGIONS}")
    for region in EIA_REGIONS:
        region = region.strip()
        try:
            results = fetch_region(region)
            if results:
                log.info(f"[{region}] Ingestion complete — {len(results)} chunk(s) saved")
            else:
                log.info(f"[{region}] Ingestion skipped (no new data)")
        except Exception as exc:
            log.error(f"[{region}] Ingestion failed: {exc}")
            raise


if __name__ == "__main__":
    run_ingestion()
