"""
Silver layer transformation — Bronze → cleaned, validated, merged parquet.

Reads all raw JSON files from data/raw/, applies cleaning rules, and writes
parquet files to data/processed/:

    eia_{REGION}_silver.parquet     — hourly demand (MWh)
    weather_{REGION}_silver.parquet — hourly weather variables
    {REGION}_silver.parquet         — inner-joined dataset (model input)

Cleaning contract:
  - Types coerced (EIA demand value is a string in the raw API response)
  - Timestamps parsed to UTC-naive datetime64[ns], indexed as 'timestamp'
  - Duplicate timestamps dropped (keep first)
  - Gaps ≤ 3 hours: linearly interpolated, flagged in 'is_interpolated' column
  - Gaps > 3 hours: left as NaN — surfaced in logs for inspection
  - No outlier removal at this stage (belongs in feature engineering)
"""

import json
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

EIA_REGIONS: list[str] = os.getenv("EIA_REGIONS", "ERCO").split(",")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_EIA_DIR     = PROJECT_ROOT / "data" / "raw" / "eia"
RAW_WEATHER_DIR = PROJECT_ROOT / "data" / "raw" / "weather"
PROCESSED_DIR   = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MAX_INTERPOLATION_GAP = 3   # hours — gaps larger than this are left as NaN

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
# EIA — load & clean
# ---------------------------------------------------------------------------


def _load_eia_raw(region: str) -> pd.DataFrame:
    """
    Read all Bronze EIA JSON files for *region* and concatenate into one DataFrame.

    Raw schema per record:
        period          str  "2019-01-01T00"
        respondent      str  "ERCO"
        respondent-name str  "Electric Reliability Council of Texas, Inc."
        type            str  "D"
        type-name       str  "Demand"
        value           str  "38397"      ← string in the API response
        value-units     str  "megawatthours"
    """
    files = sorted(RAW_EIA_DIR.glob(f"eia_{region}_D_*.json"))
    if not files:
        raise FileNotFoundError(f"No EIA raw files found for region '{region}' in {RAW_EIA_DIR}")

    frames: list[pd.DataFrame] = []
    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        records = payload["response"]["data"]
        frames.append(pd.DataFrame(records))
        log.info(f"[EIA/{region}] Loaded {len(records):,} records from {filepath.name}")

    df = pd.concat(frames, ignore_index=True)
    log.info(f"[EIA/{region}] Total raw records across all files: {len(df):,}")
    return df


def _clean_eia(df: pd.DataFrame, region: str) -> pd.DataFrame:
    """
    Clean and validate the raw EIA DataFrame.

    Steps:
    1. Parse 'period' → UTC-naive timestamp
    2. Cast 'value' string → int (MWh)
    3. Rename and select final columns
    4. Deduplicate on timestamp
    5. Set full hourly index, interpolate short gaps
    6. Log null/gap summary
    """
    # 1. Parse timestamp — format is "2019-01-01T00" (no minutes)
    df["timestamp"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=False)

    # 2. Cast demand value — API returns it as a string
    df["demand_mwh"] = pd.to_numeric(df["value"], errors="coerce")

    null_demand = df["demand_mwh"].isna().sum()
    if null_demand > 0:
        log.warning(f"[EIA/{region}] {null_demand} records had non-numeric 'value' — coerced to NaN")

    # 3. Select and rename
    df = df[["timestamp", "demand_mwh"]].copy()
    df["region"] = region

    # 4. Deduplicate
    dupes = df.duplicated(subset="timestamp").sum()
    if dupes > 0:
        log.warning(f"[EIA/{region}] Dropping {dupes} duplicate timestamps")
        df = df.drop_duplicates(subset="timestamp", keep="first")

    # 5. Reindex to a complete hourly grid and interpolate small gaps
    df = df.set_index("timestamp").sort_index()

    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
    df = df.reindex(full_index)
    df.index.name = "timestamp"

    # Track which rows we're about to interpolate
    was_null = df["demand_mwh"].isna()
    gaps = _log_gaps(was_null, region, source="EIA")

    # Interpolate only gaps ≤ MAX_INTERPOLATION_GAP hours
    df["demand_mwh"] = df["demand_mwh"].interpolate(
        method="linear",
        limit=MAX_INTERPOLATION_GAP,
        limit_direction="forward",
    )
    df["is_interpolated"] = was_null & df["demand_mwh"].notna()

    # Fill region column (lost during reindex)
    df["region"] = df["region"].ffill().bfill()

    remaining_nulls = df["demand_mwh"].isna().sum()
    log.info(
        f"[EIA/{region}] Clean dataset: {len(df):,} rows | "
        f"{gaps} gap(s) found | {df['is_interpolated'].sum()} hours interpolated | "
        f"{remaining_nulls} NaN remaining (gap > {MAX_INTERPOLATION_GAP}h)"
    )
    return df.reset_index()


# ---------------------------------------------------------------------------
# Weather — load & clean
# ---------------------------------------------------------------------------


def _load_weather_raw(region: str) -> pd.DataFrame:
    """
    Read all Bronze weather JSON files for *region*, pivot parallel arrays
    into a row-per-hour DataFrame, and concatenate across chunks.

    Open-Meteo response structure (inside each JSON file):
        hourly:
            time:               ["2018-01-02T00:00", ...]
            temperature_2m:     [12.4, ...]
            apparent_temperature:[10.1, ...]
            relative_humidity_2m:[65, ...]
            wind_speed_10m:     [14.2, ...]
            precipitation:      [0.0, ...]
            cloud_cover:        [20, ...]
    """
    files = sorted(RAW_WEATHER_DIR.glob(f"weather_{region}_*.json"))
    if not files:
        raise FileNotFoundError(f"No weather raw files found for region '{region}' in {RAW_WEATHER_DIR}")

    frames: list[pd.DataFrame] = []
    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            log.warning(f"[Weather/{region}] No hourly data in {filepath.name}, skipping")
            continue

        # Pivot: dict of lists → DataFrame (one row per hour)
        chunk_df = pd.DataFrame(hourly)
        frames.append(chunk_df)
        log.info(f"[Weather/{region}] Loaded {len(chunk_df):,} hours from {filepath.name}")

    df = pd.concat(frames, ignore_index=True)
    log.info(f"[Weather/{region}] Total raw hours across all files: {len(df):,}")
    return df


def _clean_weather(df: pd.DataFrame, region: str) -> pd.DataFrame:
    """
    Clean and validate the raw weather DataFrame.

    Steps:
    1. Parse 'time' → UTC-naive timestamp (strip :MM from "YYYY-MM-DDTHH:MM")
    2. Deduplicate on timestamp
    3. Set full hourly index, interpolate short gaps
    4. Log null/gap summary
    """
    # 1. Parse timestamp — format is "2018-01-02T00:00"
    df["timestamp"] = pd.to_datetime(df["time"], utc=False)
    # Strip minutes (already on the hour, but normalise to be safe)
    df["timestamp"] = df["timestamp"].dt.floor("h")
    df = df.drop(columns=["time"])

    weather_cols = [c for c in df.columns if c != "timestamp"]

    # 2. Deduplicate
    dupes = df.duplicated(subset="timestamp").sum()
    if dupes > 0:
        log.warning(f"[Weather/{region}] Dropping {dupes} duplicate timestamps")
        df = df.drop_duplicates(subset="timestamp", keep="first")

    # 3. Reindex to full hourly grid and interpolate
    df = df.set_index("timestamp").sort_index()
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
    df = df.reindex(full_index)
    df.index.name = "timestamp"

    was_null = df[weather_cols].isna().any(axis=1)
    _log_gaps(was_null, region, source="Weather")

    for col in weather_cols:
        df[col] = df[col].interpolate(
            method="linear",
            limit=MAX_INTERPOLATION_GAP,
            limit_direction="forward",
        )

    df["region"] = region

    remaining_nulls = df[weather_cols].isna().sum().sum()
    log.info(
        f"[Weather/{region}] Clean dataset: {len(df):,} rows | "
        f"{remaining_nulls} NaN remaining after interpolation"
    )
    return df.reset_index()


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _merge(eia_df: pd.DataFrame, weather_df: pd.DataFrame, region: str) -> pd.DataFrame:
    """
    Inner-join EIA demand and weather on 'timestamp'.

    Uses inner join: only hours where BOTH datasets have data are retained.
    This naturally handles the date-range mismatch (weather starts 2018,
    EIA ERCOT starts 2019 in the v2 API).
    """
    merged = pd.merge(eia_df, weather_df, on="timestamp", how="inner", suffixes=("", "_weather"))

    # Drop duplicate region column introduced by merge
    if "region_weather" in merged.columns:
        merged = merged.drop(columns=["region_weather"])

    merged = merged.sort_values("timestamp").reset_index(drop=True)

    log.info(
        f"[{region}] Merged dataset: {len(merged):,} rows | "
        f"{merged['timestamp'].min()} → {merged['timestamp'].max()}"
    )
    return merged


# ---------------------------------------------------------------------------
# Gap logging utility
# ---------------------------------------------------------------------------


def _log_gaps(null_mask: pd.Series, region: str, source: str) -> int:
    """
    Identify and log contiguous gap blocks in a boolean null mask.
    Returns the number of distinct gap blocks found.
    """
    if not null_mask.any():
        return 0

    # Group consecutive True values into blocks
    gap_groups = (null_mask != null_mask.shift()).cumsum()
    gaps = null_mask.groupby(gap_groups).filter(lambda x: x.all())
    gap_blocks = gaps.groupby(gap_groups[gaps.index]).size()

    for size in gap_blocks:
        status = "interpolated" if size <= MAX_INTERPOLATION_GAP else "left as NaN"
        log.warning(f"[{source}/{region}] Gap of {size}h found — will be {status}")

    return len(gap_blocks)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def run_transformation(region: str) -> dict[str, Path]:
    """
    Full Bronze → Silver pipeline for one region.

    Returns paths of the three parquet files written:
        'eia'     → data/processed/eia_{region}_silver.parquet
        'weather' → data/processed/weather_{region}_silver.parquet
        'merged'  → data/processed/{region}_silver.parquet
    """
    log.info(f"[{region}] Starting Silver transformation")

    # --- EIA ---
    eia_raw = _load_eia_raw(region)
    eia_clean = _clean_eia(eia_raw, region)
    eia_path = PROCESSED_DIR / f"eia_{region}_silver.parquet"
    eia_clean.to_parquet(eia_path, index=False, engine="pyarrow")
    log.info(f"[{region}] Saved → {eia_path.name}")

    # --- Weather ---
    weather_raw = _load_weather_raw(region)
    weather_clean = _clean_weather(weather_raw, region)
    weather_path = PROCESSED_DIR / f"weather_{region}_silver.parquet"
    weather_clean.to_parquet(weather_path, index=False, engine="pyarrow")
    log.info(f"[{region}] Saved → {weather_path.name}")

    # --- Merged ---
    merged = _merge(eia_clean, weather_clean, region)
    merged_path = PROCESSED_DIR / f"{region}_silver.parquet"
    merged.to_parquet(merged_path, index=False, engine="pyarrow")
    log.info(f"[{region}] Saved → {merged_path.name}")

    return {"eia": eia_path, "weather": weather_path, "merged": merged_path}


def run_all() -> None:
    """Entry point: run Silver transformation for all configured regions."""
    log.info(f"Starting Silver transformation for regions: {EIA_REGIONS}")
    for region in EIA_REGIONS:
        region = region.strip()
        try:
            paths = run_transformation(region)
            log.info(f"[{region}] Transformation complete — {len(paths)} files written")
        except Exception as exc:
            log.error(f"[{region}] Transformation failed: {exc}")
            raise


if __name__ == "__main__":
    run_all()
