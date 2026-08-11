"""Pump Sensor Dataset (Kaggle) loader."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.config import (
    PUMP_DIR,
    PUMP_FAULT_LABEL,
    PUMP_HZ,
    PUMP_NORMAL_LABEL,
    PUMP_STATUS_COL,
    RANDOM_SEED,
)
from pipeline.features import windows_from_dataframe

_SENSOR_COL_PATTERN = "sensor_"
_VAR_THRESHOLD = 1e-6
_NAN_FRACTION_THRESHOLD = 0.30
_FFILL_LIMIT = 3


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read pump_sensor.csv and parse timestamp as a DatetimeIndex."""
    path = Path(path)
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return df


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Clean sensor columns.

    Steps:
      1. Identify all sensor_* columns.
      2. Drop sensors with variance < 1e-6 (near-constant).
      3. Drop sensors with >30% NaN values.
      4. Forward-fill remaining NaN values (max 3 consecutive).

    Returns
    -------
    cleaned_df : DataFrame with only the kept sensor columns plus machine_status.
    kept_cols  : list of kept sensor column names.
    """
    sensor_cols = [c for c in df.columns if c.startswith(_SENSOR_COL_PATTERN)]

    # Step 1: drop near-constant sensors
    variances = df[sensor_cols].var()
    non_const = variances[variances >= _VAR_THRESHOLD].index.tolist()

    # Step 2: drop high-NaN sensors
    nan_fractions = df[non_const].isna().mean()
    low_nan = nan_fractions[nan_fractions <= _NAN_FRACTION_THRESHOLD].index.tolist()

    # Step 3: forward-fill remaining NaN
    cleaned = df[low_nan + [PUMP_STATUS_COL]].copy()
    cleaned[low_nan] = cleaned[low_nan].ffill(limit=_FFILL_LIMIT)

    return cleaned, low_nan


def get_pump_path() -> Optional[Path]:
    """
    Locate pump_sensor.csv.

    Checks:
      1. PUMP_DIR / pump_sensor.csv
      2. ~/Downloads/pump_sensor.csv

    Returns the first existing path, or None if not found.
    """
    candidates = [
        PUMP_DIR / "pump_sensor.csv",
        Path.home() / "Downloads" / "pump_sensor.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def get_sensor_cols(df: pd.DataFrame) -> list[str]:
    """Return the list of kept sensor columns after preprocessing."""
    _, kept = preprocess(df)
    return kept


def load_pump_for_training(
    window_sec: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and preprocess the Pump Sensor dataset and extract feature windows.

    Since the pump dataset is recorded at 1-minute resolution (PUMP_HZ = 1/60),
    window_rows = max(1, window_sec // 60).

    Split strategy
    --------------
    - All-NORMAL windows -> 80% train, 20% val (X_normal_train, X_normal_val)
    - All other windows (BROKEN or RECOVERING present) -> test set
      with y_test labels: 1 if majority of window rows are BROKEN, else 0

    Parameters
    ----------
    window_sec : desired window duration in seconds (default 30)

    Returns
    -------
    X_normal_train : np.ndarray, shape (n_train, n_features)
    X_normal_val   : np.ndarray, shape (n_val,   n_features)
    X_test         : np.ndarray, shape (n_test,  n_features)
    y_test         : np.ndarray, shape (n_test,), dtype int32  (1=BROKEN)
    """
    csv_path = get_pump_path()
    if csv_path is None:
        raise FileNotFoundError(
            "pump_sensor.csv not found. Expected at "
            f"{PUMP_DIR / 'pump_sensor.csv'} or ~/Downloads/pump_sensor.csv"
        )

    raw_df = load_raw(csv_path)
    df, sensor_cols = preprocess(raw_df)

    # Compute rows per window given 1-min resolution
    window_rows = max(1, window_sec // 60)

    # Binary anomaly label: 1 where machine_status == PUMP_FAULT_LABEL ("BROKEN")
    df = df.copy()
    df["anomaly"] = (df[PUMP_STATUS_COL] == PUMP_FAULT_LABEL).astype(int)

    # Extract all windows with labels
    X_all, y_all = windows_from_dataframe(
        df,
        sensor_cols=sensor_cols,
        window_rows=window_rows,
        label_col="anomaly",
    )

    if y_all is None:
        raise RuntimeError("windows_from_dataframe returned no labels.")

    # Identify windows that are fully NORMAL
    # A window is fully NORMAL if none of its rows are anomalous (label == 0)
    # We also need to ensure no RECOVERING rows; recompute using machine_status.
    # Re-extract window-level status to filter out RECOVERING windows from normal set.
    n = len(df)
    window_status: list[str] = []
    step = window_rows
    for start in range(0, n - window_rows + 1, step):
        chunk_status = df[PUMP_STATUS_COL].iloc[start : start + window_rows]
        statuses = set(chunk_status.unique())
        if statuses == {PUMP_NORMAL_LABEL}:
            window_status.append("all_normal")
        elif PUMP_FAULT_LABEL in statuses:
            window_status.append("has_broken")
        else:
            window_status.append("other")

    window_status_arr = np.array(window_status)

    # Normal windows: all rows are NORMAL
    normal_mask = window_status_arr == "all_normal"
    # Test windows: contain at least one BROKEN row or are non-normal
    # (windows that are "other" i.e. RECOVERING only are excluded from test)
    test_mask = window_status_arr == "has_broken"

    X_normal = X_all[normal_mask]
    X_test = X_all[test_mask]
    y_test = y_all[test_mask].astype(np.int32)

    # Split normal windows into train/val (80/20)
    if len(X_normal) < 2:
        X_normal_train = X_normal
        X_normal_val = X_normal[:0]  # empty
    else:
        X_normal_train, X_normal_val = train_test_split(
            X_normal,
            test_size=0.2,
            random_state=RANDOM_SEED,
            shuffle=True,
        )

    return X_normal_train, X_normal_val, X_test, y_test
