"""
SKAB dataset loader for the IEEE IoT Journal Kafka anomaly detection project.

Expected on-disk layout (any of the searched roots):
    <root>/anomaly-free/anomaly-free.csv   — normal operation
    <root>/other/*.csv                     — fault files
    <root>/valve1/*.csv                    — fault files
    <root>/valve2/*.csv                    — fault files

Each fault CSV has a datetime index, 8 sensor columns, an 'anomaly' column,
and a 'changepoint' column (semicolon-delimited).
The anomaly-free CSV has only the 8 sensor columns (no anomaly/changepoint).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.config import (
    RANDOM_SEED,
    SKAB_CHANNELS,
    SKAB_DIR,
    SKAB_HZ,
)
from pipeline.features import windows_from_dataframe

logger = logging.getLogger(__name__)

# Subdirectories that contain fault files
_FAULT_SUBDIRS = ("other", "valve1", "valve2")

# Candidate root locations, in priority order
_CANDIDATE_ROOTS: list[Path] = [
    # Conference project path (where the data actually lives)
    Path("/home/zuhaib/Projects_files/DRDO/Kafka_IIOT_Anomaly/kafka-anomaly/data/skab/data"),
    # Journal project symlink / copy
    SKAB_DIR / "data",
    SKAB_DIR,
    # Common Kaggle / home paths
    Path.home() / "SKAB" / "data",
    Path.home() / "SKAB",
    Path("/kaggle/input/skab/data"),
    Path("/kaggle/input/skab"),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    """Read a SKAB CSV (semicolon-separated, datetime index)."""
    df = pd.read_csv(path, sep=";", index_col=0, parse_dates=True)
    df.index.name = "datetime"
    return df


def _iter_fault_csvs(root: Path):
    """Yield (path, subdir_name) for every fault CSV under root."""
    for subdir in _FAULT_SUBDIRS:
        fault_dir = root / subdir
        if fault_dir.is_dir():
            for csv_path in sorted(fault_dir.glob("*.csv")):
                yield csv_path, subdir


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_skab_root() -> Path:
    """
    Search known locations for the SKAB data root directory.

    The root is the directory that contains subdirectories named
    'anomaly-free', 'other', 'valve1', and/or 'valve2'.

    Returns
    -------
    Path
        Resolved path to the SKAB data root.

    Raises
    ------
    FileNotFoundError
        If no valid SKAB root is found in any candidate location.
    """
    for candidate in _CANDIDATE_ROOTS:
        resolved = candidate.expanduser().resolve()
        normal_file = resolved / "anomaly-free" / "anomaly-free.csv"
        if normal_file.is_file():
            logger.info("SKAB root found: %s", resolved)
            return resolved

    searched = "\n  ".join(str(p.expanduser()) for p in _CANDIDATE_ROOTS)
    raise FileNotFoundError(
        "SKAB data root not found. Searched:\n  " + searched
        + "\nPlace the dataset at one of these locations or update SKAB_DIR in config.py."
    )


def get_sensor_cols() -> list[str]:
    """Return the ordered list of SKAB sensor column names from config."""
    return list(SKAB_CHANNELS)


def load_normal_df() -> pd.DataFrame:
    """
    Load the anomaly-free file and return a DataFrame of sensor readings.

    Returns
    -------
    pd.DataFrame
        Shape (n_rows, 8) with only the SKAB_CHANNELS columns and a
        datetime index.  Any anomaly/changepoint columns are dropped.
    """
    root = find_skab_root()
    path = root / "anomaly-free" / "anomaly-free.csv"
    df = _read_csv(path)

    # Keep only sensor columns that are present (defensive against schema drift)
    present = [c for c in SKAB_CHANNELS if c in df.columns]
    missing = [c for c in SKAB_CHANNELS if c not in df.columns]
    if missing:
        logger.warning("Normal file missing sensor columns: %s", missing)

    return df[present].copy()


def load_fault_dfs() -> list[pd.DataFrame]:
    """
    Load all fault CSV files from other/, valve1/, valve2/.

    Returns
    -------
    list[pd.DataFrame]
        One DataFrame per fault file.  Each has SKAB_CHANNELS columns plus
        an 'anomaly' column (int 0/1).  The 'changepoint' column is dropped.
        Files that cannot be parsed are skipped with a warning.
    """
    root = find_skab_root()
    dfs: list[pd.DataFrame] = []

    for csv_path, subdir in _iter_fault_csvs(root):
        try:
            df = _read_csv(csv_path)
        except Exception as exc:
            logger.warning("Skipping %s — read error: %s", csv_path, exc)
            continue

        present = [c for c in SKAB_CHANNELS if c in df.columns]
        if not present:
            logger.warning("Skipping %s — no sensor columns found", csv_path)
            continue

        keep_cols = present.copy()
        if "anomaly" in df.columns:
            df["anomaly"] = df["anomaly"].fillna(0).astype(int)
            keep_cols.append("anomaly")
        else:
            # Some edge-case files might lack the label; treat as all-anomaly
            logger.warning(
                "%s has no 'anomaly' column; labelling all rows as anomalous", csv_path
            )
            df["anomaly"] = 1
            keep_cols.append("anomaly")

        # Drop changepoint — not needed for detection
        dfs.append(df[keep_cols].copy())

    logger.info("Loaded %d fault DataFrames from %s", len(dfs), root)
    return dfs


def load_skab_for_training(
    window_sec: float = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load SKAB and produce ready-to-use numpy arrays for anomaly detectors.

    Parameters
    ----------
    window_sec : float
        Window length in seconds.  At SKAB_HZ = 1 Hz this equals the number
        of rows per window.

    Returns
    -------
    X_normal_train : np.ndarray, shape (n_train_windows, n_features)
        Normal windows used to fit / calibrate detectors.
    X_normal_val : np.ndarray, shape (n_val_windows, n_features)
        Normal windows held out for threshold selection.
    X_test : np.ndarray, shape (n_test_windows, n_features)
        All windows from all fault files (normal + anomalous rows mixed).
    y_test : np.ndarray, shape (n_test_windows,), dtype int32
        Binary window-level labels: 1 = anomalous majority, 0 = normal.

    Notes
    -----
    - The 80/20 train/val split of normal data is stratification-free (all
      labels are 0) and uses RANDOM_SEED for reproducibility.
    - Fault files are concatenated in sorted order (other, valve1, valve2);
      each file contributes non-overlapping tumbling windows.
    - Windows shorter than window_rows are discarded by windows_from_dataframe.
    """
    window_rows = max(1, int(round(window_sec * SKAB_HZ)))
    sensor_cols = get_sensor_cols()

    # --- Normal data ---------------------------------------------------------
    normal_df = load_normal_df()
    X_normal, _ = windows_from_dataframe(
        normal_df,
        sensor_cols=sensor_cols,
        window_rows=window_rows,
        label_col=None,       # no label column in anomaly-free file
    )

    if len(X_normal) == 0:
        raise ValueError(
            f"Normal data produced 0 windows with window_rows={window_rows}. "
            f"Normal DataFrame has {len(normal_df)} rows."
        )

    X_normal_train, X_normal_val = train_test_split(
        X_normal,
        test_size=0.20,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # --- Fault / test data ---------------------------------------------------
    fault_dfs = load_fault_dfs()
    if not fault_dfs:
        raise ValueError("No fault DataFrames loaded — check SKAB directory.")

    X_test_parts: list[np.ndarray] = []
    y_test_parts: list[np.ndarray] = []

    for df in fault_dfs:
        X_part, y_part = windows_from_dataframe(
            df,
            sensor_cols=sensor_cols,
            window_rows=window_rows,
            label_col="anomaly",
        )
        if len(X_part) == 0:
            continue
        X_test_parts.append(X_part)
        # y_part is guaranteed non-None because label_col is present
        y_test_parts.append(y_part)  # type: ignore[arg-type]

    if not X_test_parts:
        raise ValueError(
            f"All fault DataFrames produced 0 windows with window_rows={window_rows}."
        )

    X_test = np.vstack(X_test_parts)
    y_test = np.concatenate(y_test_parts).astype(np.int32)

    logger.info(
        "SKAB training split — X_normal_train: %s  X_normal_val: %s  "
        "X_test: %s  anomaly_rate: %.1f%%",
        X_normal_train.shape,
        X_normal_val.shape,
        X_test.shape,
        100.0 * y_test.mean(),
    )

    return X_normal_train, X_normal_val, X_test, y_test


def _raw_windows_from_df(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window_rows: int,
    label_col: str | None = None,
    stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return raw sensor windows (N, W, C) without feature extraction.

    stride : step between window starts. Defaults to ``window_rows``
        (non-overlapping) which is what the test set must use for fair,
        label-aligned evaluation. Training data may pass a smaller stride to
        produce overlapping windows (sliding-window augmentation), which is
        essential for fitting deep sequence models at larger window sizes.
    """
    step = window_rows if stride is None else max(1, int(stride))
    X_list, y_list = [], []
    n = len(df)
    for start in range(0, n - window_rows + 1, step):
        chunk = df.iloc[start : start + window_rows]
        raw = chunk[sensor_cols].values.astype(np.float32)  # (W, C)
        X_list.append(raw)
        if label_col and label_col in df.columns:
            majority = int((chunk[label_col].sum() / window_rows) >= 0.5)
            y_list.append(majority)

    if not X_list:
        return np.empty((0, window_rows, len(sensor_cols)), dtype=np.float32), None

    X = np.stack(X_list)          # (N, W, C)
    y = np.array(y_list, dtype=np.int32) if y_list else None
    return X, y


def load_skab_raw_for_training(
    window_sec: float = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like load_skab_for_training but returns raw sensor arrays (N, W, C).

    Used to train deep sequence models that operate on raw sensor readings.

    Returns
    -------
    X_normal_train : (n_train, W, C)
    X_normal_val   : (n_val, W, C)
    X_test         : (n_test, W, C)
    y_test         : (n_test,) int32
    """
    window_rows = max(1, int(round(window_sec * SKAB_HZ)))
    sensor_cols = get_sensor_cols()

    # Normal/training windows use sliding-window OVERLAP (small stride) so that
    # deep sequence models get enough samples at larger window sizes. Without
    # this, W=30/60 yield only ~150-300 windows — far too few to fit a
    # transformer (the cause of the previously near-zero deep-model scores).
    # The test set below stays non-overlapping for label-aligned, fair eval.
    train_stride = max(1, window_rows // 6)
    normal_df = load_normal_df()
    X_normal, _ = _raw_windows_from_df(
        normal_df, sensor_cols, window_rows, label_col=None, stride=train_stride
    )

    if len(X_normal) == 0:
        raise ValueError(f"Normal data produced 0 raw windows with window_rows={window_rows}.")

    # Cap to keep CPU deep-training tractable while still ample (>> 250).
    _MAX_TRAIN_WINDOWS = 6000
    if len(X_normal) > _MAX_TRAIN_WINDOWS:
        rng = np.random.RandomState(RANDOM_SEED)
        idx = rng.choice(len(X_normal), _MAX_TRAIN_WINDOWS, replace=False)
        X_normal = X_normal[np.sort(idx)]

    X_normal_train, X_normal_val = train_test_split(
        X_normal, test_size=0.20, random_state=RANDOM_SEED, shuffle=True
    )

    fault_dfs = load_fault_dfs()
    X_test_parts, y_test_parts = [], []
    for df in fault_dfs:
        # Non-overlapping test windows (stride defaults to window_rows).
        X_part, y_part = _raw_windows_from_df(df, sensor_cols, window_rows, label_col="anomaly")
        if len(X_part) == 0:
            continue
        X_test_parts.append(X_part)
        y_test_parts.append(y_part)

    X_test = np.concatenate(X_test_parts)
    y_test = np.concatenate(y_test_parts).astype(np.int32)

    logger.info(
        "SKAB raw split — X_normal_train: %s  X_val: %s  X_test: %s  anom: %.1f%%",
        X_normal_train.shape, X_normal_val.shape, X_test.shape,
        100.0 * y_test.mean(),
    )
    return X_normal_train, X_normal_val, X_test, y_test
