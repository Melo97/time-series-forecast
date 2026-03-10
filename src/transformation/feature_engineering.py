"""
Gold layer transformation — Silver → model-ready feature store.

Reads the merged Silver parquet for each region and produces a single Gold
parquet at data/features/{REGION}_gold.parquet.

Feature groups produced
-----------------------
Temporal
    hour, day_of_week, month, quarter, day_of_year, week_of_year,
    is_weekend, is_holiday

Lag features  (demand_mwh, shifted back)
    lag_1h, lag_24h, lag_48h, lag_168h (1-week prior same hour)

Rolling statistics  (computed on demand_mwh, min_periods=1)
    rolling_mean_24h, rolling_std_24h
    rolling_mean_7d,  rolling_std_7d
    rolling_mean_30d, rolling_p10_30d, rolling_p90_30d

Fourier encoding  (smooth representation of cyclical patterns)
    fourier_sin_24h,  fourier_cos_24h   — daily cycle
    fourier_sin_168h, fourier_cos_168h  — weekly cycle
    fourier_sin_8766h, fourier_cos_8766h — annual cycle

Weather interactions
    temp_squared          — non-linear heating/cooling load
    apparent_temp_squared
    temp_x_hour           — temperature × hour interaction

Target-encoding proxy
    demand_hour_avg  — historical mean demand for each hour-of-day
                       (computed on the full dataset, no leakage guard here —
                        apply proper cross-validation splits downstream)
"""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

try:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    _USE_PANDAS_HOLIDAYS = True
except ImportError:
    _USE_PANDAS_HOLIDAYS = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

EIA_REGIONS: list[str] = os.getenv("EIA_REGIONS", "ERCO").split(",")

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_DIR  = PROJECT_ROOT / "data" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

# Rolling window sizes (in hours)
ROLL_24H  = 24
ROLL_7D   = 24 * 7
ROLL_30D  = 24 * 30

# Fourier cycle lengths (in hours)
CYCLE_DAILY  = 24
CYCLE_WEEKLY = 24 * 7
CYCLE_ANNUAL = 24 * 365.25  # ~8766 h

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
# Feature builders
# ---------------------------------------------------------------------------


def _temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract calendar features from the 'timestamp' column.
    Holiday flag uses the US Federal holiday calendar.
    """
    ts = df["timestamp"]

    df["hour"]         = ts.dt.hour
    df["day_of_week"]  = ts.dt.dayofweek          # 0=Mon … 6=Sun
    df["month"]        = ts.dt.month
    df["quarter"]      = ts.dt.quarter
    df["day_of_year"]  = ts.dt.dayofyear
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)

    if _USE_PANDAS_HOLIDAYS:
        cal      = USFederalHolidayCalendar()
        holidays = cal.holidays(start=ts.min(), end=ts.max())
        df["is_holiday"] = ts.dt.normalize().isin(holidays).astype(int)
    else:
        df["is_holiday"] = 0
        log.warning("USFederalHolidayCalendar not available — is_holiday set to 0")

    return df


def _lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Shift demand_mwh to create autoregressive lag features.
    NaN values for the first N rows are expected and left as-is.
    """
    demand = df["demand_mwh"]
    df["lag_1h"]   = demand.shift(1)
    df["lag_24h"]  = demand.shift(24)
    df["lag_48h"]  = demand.shift(48)
    df["lag_168h"] = demand.shift(168)
    return df


def _rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute trailing rolling statistics on demand_mwh.
    min_periods=1 avoids NaN at the start of the series.
    """
    demand = df["demand_mwh"]

    # 24-hour window
    roll_24 = demand.rolling(ROLL_24H, min_periods=1)
    df["rolling_mean_24h"] = roll_24.mean()
    df["rolling_std_24h"]  = roll_24.std()

    # 7-day window
    roll_7d = demand.rolling(ROLL_7D, min_periods=1)
    df["rolling_mean_7d"] = roll_7d.mean()
    df["rolling_std_7d"]  = roll_7d.std()

    # 30-day window
    roll_30d = demand.rolling(ROLL_30D, min_periods=1)
    df["rolling_mean_30d"] = roll_30d.mean()
    df["rolling_p10_30d"]  = roll_30d.quantile(0.10)
    df["rolling_p90_30d"]  = roll_30d.quantile(0.90)

    return df


def _fourier_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sine/cosine Fourier terms to encode cyclical seasonality.

    For each cycle length C (hours), the index position t within the cycle is:
        t_mod = (row_number mod C)

    Using row_number (integer offset from the start of the series) keeps the
    encoding aligned with the actual hourly step even when there are missing
    rows (rare after Silver cleaning).
    """
    t = np.arange(len(df))  # integer time index

    for cycle, label in [
        (CYCLE_DAILY,  "24h"),
        (CYCLE_WEEKLY, "168h"),
        (CYCLE_ANNUAL, "8766h"),
    ]:
        df[f"fourier_sin_{label}"] = np.sin(2 * np.pi * t / cycle)
        df[f"fourier_cos_{label}"] = np.cos(2 * np.pi * t / cycle)

    return df


def _weather_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived weather interaction features.
    These capture non-linear and cross-variable effects on electricity demand.
    """
    temp = df["temperature_2m"]
    app  = df["apparent_temperature"]

    df["temp_squared"]          = temp ** 2
    df["apparent_temp_squared"] = app ** 2
    df["temp_x_hour"]           = temp * df["hour"]

    return df


def _target_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute historical mean demand per hour-of-day across the full dataset.

    Note: this is a *global* encoding computed on all available data and is
    intended as a summary feature. During model training you should recompute
    this encoding from the training fold only to prevent leakage.
    """
    hour_avg = df.groupby("hour")["demand_mwh"].transform("mean")
    df["demand_hour_avg"] = hour_avg
    return df


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def build_gold(region: str) -> Path:
    """
    Full Silver → Gold pipeline for one region.

    Reads  : data/processed/{region}_silver.parquet
    Writes : data/features/{region}_gold.parquet
    Returns: Path of the Gold parquet file written.
    """
    silver_path = PROCESSED_DIR / f"{region}_silver.parquet"
    if not silver_path.exists():
        raise FileNotFoundError(
            f"Silver file not found: {silver_path}\n"
            "Run the Silver transformation first (src/transformation/cleaning.py)."
        )

    log.info(f"[{region}] Loading Silver dataset from {silver_path.name}")
    df = pd.read_parquet(silver_path)

    # Ensure chronological order before computing any lag / rolling features
    df = df.sort_values("timestamp").reset_index(drop=True)

    log.info(f"[{region}] Silver shape: {df.shape} | {df['timestamp'].min()} → {df['timestamp'].max()}")

    # --- Feature engineering pipeline ---
    df = _temporal_features(df)
    log.info(f"[{region}] Temporal features added")

    df = _lag_features(df)
    log.info(f"[{region}] Lag features added")

    df = _rolling_features(df)
    log.info(f"[{region}] Rolling statistics added")

    df = _fourier_features(df)
    log.info(f"[{region}] Fourier features added")

    df = _weather_interactions(df)
    log.info(f"[{region}] Weather interaction features added")

    df = _target_encoding(df)
    log.info(f"[{region}] Target encoding added")

    # Summary
    n_features = len(df.columns) - 2  # exclude timestamp and demand_mwh
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if not null_cols.empty:
        log.warning(f"[{region}] Columns with NaN after feature engineering:\n{null_cols}")

    # Write Gold parquet
    gold_path = FEATURES_DIR / f"{region}_gold.parquet"
    df.to_parquet(gold_path, index=False, engine="pyarrow")
    log.info(f"[{region}] Gold dataset written → {gold_path.name} | shape: {df.shape} | {n_features} feature columns")

    return gold_path


def run_all() -> None:
    """Entry point: build Gold for all configured regions."""
    log.info(f"Starting Gold feature engineering for regions: {EIA_REGIONS}")
    for region in EIA_REGIONS:
        region = region.strip()
        try:
            path = build_gold(region)
            log.info(f"[{region}] Gold complete → {path}")
        except Exception as exc:
            log.error(f"[{region}] Gold build failed: {exc}")
            raise


if __name__ == "__main__":
    run_all()
