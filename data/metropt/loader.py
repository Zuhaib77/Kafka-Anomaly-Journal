"""
MetroPT-3 Dataset loader for IEEE IoT Journal paper.

Reference:
    Veloso, B. et al. "MetroPT: A Benchmark Dataset for Predictive Maintenance."
    Scientific Data 9, 764 (2022). https://doi.org/10.1038/s41597-022-01877-3

Dataset:
    UCI ML Repository: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
    1 Hz, 15 channels (7 analogue + 8 digital), metro train air compressor.
    4 labeled air-leak failure events identified by maintenance logs.

On-disk layout (expected):
    <METROPT_DIR>/MetroPT3.csv

Failure events (from paper Table 3):
    The CSV contains a column 'failures' (0/1) OR failures are identified by
    anomaly timestamps documented in the paper. We check for a 'failures' column
    first; if absent, we apply the paper's known failure windows.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.config import (
    METROPT_CHANNELS,
    METROPT_CSV,
    METROPT_DIR,
    METROPT_HZ,
    METROPT_TIMESTAMP_COL,
    RANDOM_SEED,
)
from pipeline.features import windows_from_dataframe

logger = logging.getLogger(__name__)

# Known failure windows from Veloso et al. 2022, Table 3 (air-leak events)
# Format: (start_inclusive, end_inclusive) as strings parseable by pd.Timestamp
_FAILURE_WINDOWS = [
    ("2020-02-03 04:00:00", "2020-02-03 12:00:00"),
    ("2020-02-07 16:00:00", "2020-02-08 00:00:00"),
    ("2020-02-09 04:00:00", "2020-02-09 12:00:00"),
    ("2020-02-13 00:00:00", "2020-02-13 08:00:00"),
]


def find_metropt_csv() -> Path:
    # UCI zip contains "MetroPT3(AirCompressor).csv"; also accept common variants
    candidates = [
        METROPT_DIR / METROPT_CSV,
        METROPT_DIR / "MetroPT3(AirCompressor).csv",
        METROPT_DIR / "metropt3.csv",
        METROPT_DIR / "MetroPT-3.csv",
        METROPT_DIR / "MetroPT3.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"MetroPT-3 CSV not found. Expected at: {METROPT_DIR / METROPT_CSV}\n"
        "Download from: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset"
    )


def load_raw() -> pd.DataFrame:
    """Load MetroPT3.csv and parse timestamp index."""
    path = find_metropt_csv()
    logger.info("Loading MetroPT-3 from %s", path)
    df = pd.read_csv(path, parse_dates=[METROPT_TIMESTAMP_COL],
                     index_col=METROPT_TIMESTAMP_COL, low_memory=False)
    df.index.name = "timestamp"
    logger.info("MetroPT-3 raw shape: %s", df.shape)
    return df


def _build_anomaly_column(df: pd.DataFrame) -> pd.Series:
    """
    Return a binary (0/1) anomaly Series aligned with df.index.

    Uses 'failures' column if present; otherwise applies the known
    failure windows from the published paper.
    """
    if "failures" in df.columns:
        return df["failures"].fillna(0).astype(int)

    labels = pd.Series(0, index=df.index, dtype=int, name="anomaly")
    for start, end in _FAILURE_WINDOWS:
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        labels[mask] = 1
    anom_rate = labels.mean() * 100
    logger.info("MetroPT-3 anomaly rate (paper windows): %.2f%%", anom_rate)
    return labels


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Select sensor columns, fill missing values, attach anomaly label.

    Returns (processed_df, sensor_cols).
    processed_df has the selected sensor columns + 'anomaly' column.
    """
    # Identify available channels
    available = [c for c in METROPT_CHANNELS if c in df.columns]
    missing = [c for c in METROPT_CHANNELS if c not in df.columns]
    if missing:
        logger.warning("MetroPT-3: missing expected columns: %s", missing)
    if not available:
        # Fall back: use all numeric non-label columns
        available = [c for c in df.select_dtypes(include="number").columns
                     if c not in ("failures", "anomaly")]
        logger.warning("Using all numeric columns as sensors: %s", available)

    sensor_cols = available
    out = df[sensor_cols].copy()

    # Forward-fill up to 5 steps, then drop remaining NaN rows
    out = out.ffill(limit=5).dropna()

    # Attach anomaly label
    out["anomaly"] = _build_anomaly_column(df).reindex(out.index).fillna(0).astype(int)

    anom_pct = out["anomaly"].mean() * 100
    logger.info(
        "MetroPT-3 preprocessed: %d rows, %d sensors, anomaly_rate=%.2f%%",
        len(out), len(sensor_cols), anom_pct,
    )
    return out, sensor_cols


def load_metropt_for_training(
    window_sec: float = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MetroPT-3 and return windowed arrays for anomaly detector training.

    Mirrors the interface of load_skab_for_training():
        X_normal_train : (n_train, n_features)  — normal windows for fit
        X_normal_val   : (n_val, n_features)    — normal windows for threshold calibration
        X_test         : (n_test, n_features)   — all windows from failure periods
        y_test         : (n_test,) int32        — binary window-level labels

    Strategy:
        - Normal: rows where anomaly=0 → split 80/20 train/val
        - Test: a balanced window around each failure event (±12h) to keep
          the test set manageable and ensure anomaly windows are present.
    """
    window_rows = max(1, int(round(window_sec * METROPT_HZ)))

    df_raw = load_raw()
    df, sensor_cols = preprocess(df_raw)

    # --- Split normal vs fault periods -----------------------------------
    df_normal = df[df["anomaly"] == 0]
    df_fault  = df[df["anomaly"] == 1]

    if len(df_fault) == 0:
        raise ValueError(
            "MetroPT-3: no anomaly rows found. "
            "Check failure window timestamps in loader._FAILURE_WINDOWS."
        )

    # --- Normal windows --------------------------------------------------
    X_normal, _ = windows_from_dataframe(
        df_normal, sensor_cols=sensor_cols,
        window_rows=window_rows, label_col=None,
    )
    if len(X_normal) == 0:
        raise ValueError("MetroPT-3: 0 normal windows extracted.")

    # Cap normal windows at 5000 to keep memory reasonable
    if len(X_normal) > 5000:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_normal), size=5000, replace=False)
        X_normal = X_normal[idx]

    X_normal_train, X_normal_val = train_test_split(
        X_normal, test_size=0.20, random_state=RANDOM_SEED, shuffle=True,
    )

    # --- Test windows: balanced window around failure events -------------
    # Include all fault rows + an equal amount of nearby normal rows
    test_parts_X, test_parts_y = [], []
    for start_str, end_str in _FAILURE_WINDOWS:
        t_start = pd.Timestamp(start_str) - pd.Timedelta(hours=12)
        t_end   = pd.Timestamp(end_str)   + pd.Timedelta(hours=12)
        chunk = df[(df.index >= t_start) & (df.index <= t_end)]
        if len(chunk) < window_rows:
            continue
        X_chunk, y_chunk = windows_from_dataframe(
            chunk, sensor_cols=sensor_cols,
            window_rows=window_rows, label_col="anomaly",
        )
        if len(X_chunk) > 0:
            test_parts_X.append(X_chunk)
            test_parts_y.append(y_chunk)

    if not test_parts_X:
        raise ValueError("MetroPT-3: no test windows extracted around failure events.")

    X_test = np.vstack(test_parts_X)
    y_test = np.concatenate(test_parts_y).astype(np.int32)

    anom_rate = y_test.mean() * 100
    logger.info(
        "MetroPT-3 split — X_normal_train: %s  X_normal_val: %s  "
        "X_test: %s  anomaly_rate: %.1f%%",
        X_normal_train.shape, X_normal_val.shape, X_test.shape, anom_rate,
    )
    return X_normal_train, X_normal_val, X_test, y_test


def load_metropt_raw_for_training(
    window_sec: float = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like load_metropt_for_training but returns raw (N, W, C) arrays for deep models."""
    from data.skab.loader import _raw_windows_from_df  # reuse helper

    window_rows = max(1, int(round(window_sec * METROPT_HZ)))
    df_raw = load_raw()
    df, sensor_cols = preprocess(df_raw)

    df_normal = df[df["anomaly"] == 0]
    X_normal_raw = np.stack([
        df_normal[sensor_cols].values[i:i+window_rows]
        for i in range(0, len(df_normal) - window_rows + 1, window_rows)
    ]).astype(np.float32)

    if len(X_normal_raw) > 5000:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_normal_raw), size=5000, replace=False)
        X_normal_raw = X_normal_raw[idx]

    X_normal_train, X_normal_val = train_test_split(
        X_normal_raw, test_size=0.20, random_state=RANDOM_SEED, shuffle=True,
    )

    test_parts_X, test_parts_y = [], []
    for start_str, end_str in _FAILURE_WINDOWS:
        t_start = pd.Timestamp(start_str) - pd.Timedelta(hours=12)
        t_end   = pd.Timestamp(end_str)   + pd.Timedelta(hours=12)
        chunk = df[(df.index >= t_start) & (df.index <= t_end)]
        X_chunk, y_chunk = _raw_windows_from_df(
            chunk, sensor_cols, window_rows, label_col="anomaly"
        )
        if len(X_chunk) > 0:
            test_parts_X.append(X_chunk)
            test_parts_y.append(y_chunk)

    X_test = np.concatenate(test_parts_X)
    y_test = np.concatenate(test_parts_y).astype(np.int32)

    logger.info(
        "MetroPT-3 raw split — train: %s  val: %s  test: %s  anom: %.1f%%",
        X_normal_train.shape, X_normal_val.shape, X_test.shape,
        100.0 * y_test.mean(),
    )
    return X_normal_train, X_normal_val, X_test, y_test
