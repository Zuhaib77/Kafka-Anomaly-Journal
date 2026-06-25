"""
Unified feature extractor.

Takes a window DataFrame (any number of sensor columns) and returns a
fixed-length feature vector of shape (n_channels × N_STATS,).

Statistics per channel (11):
  mean, std, min, max, median, iqr,
  skewness, kurtosis, autocorr_lag1, dom_fft_freq, rms
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from pipeline.config import STAT_NAMES, N_STATS


def extract_window(window: pd.DataFrame, sensor_cols: list[str]) -> np.ndarray:
    """
    Extract feature vector from a single window.

    Parameters
    ----------
    window      : DataFrame of shape (rows, ≥n_channels); may contain extra cols
    sensor_cols : ordered list of sensor column names to use

    Returns
    -------
    np.ndarray of shape (len(sensor_cols) * N_STATS,)  — dtype float32
    """
    if len(window) == 0:
        return np.zeros(len(sensor_cols) * N_STATS, dtype=np.float32)

    feats = []
    for col in sensor_cols:
        x = window[col].to_numpy(dtype=float)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        mean    = np.mean(x)
        std     = np.std(x, ddof=0) + 1e-9
        mn      = np.min(x)
        mx      = np.max(x)
        median  = np.median(x)
        iqr     = float(np.percentile(x, 75) - np.percentile(x, 25))
        # Guard against constant signals (std=0) to avoid catastrophic cancellation
        if len(x) > 2 and std > 1e-6:
            skew = float(sp_stats.skew(x))
            kurt = float(sp_stats.kurtosis(x))
        else:
            skew, kurt = 0.0, 0.0

        if len(x) > 2 and std > 1e-6:
            autocorr = float(pd.Series(x).autocorr(lag=1))
            autocorr = 0.0 if np.isnan(autocorr) else autocorr
        else:
            autocorr = 0.0

        if len(x) >= 4:
            fft_mag = np.abs(np.fft.rfft(x - mean))[1:]   # skip DC
            dom_freq = float(np.argmax(fft_mag) + 1) / len(x) if len(fft_mag) > 0 else 0.0
        else:
            dom_freq = 0.0

        rms = float(np.sqrt(np.mean(x ** 2)))

        feats.extend([mean, std, mn, mx, median, iqr, skew, kurt, autocorr, dom_freq, rms])

    return np.array(feats, dtype=np.float32)


def extract_windows_batch(
    windows: list[pd.DataFrame], sensor_cols: list[str]
) -> np.ndarray:
    """Vectorised batch extraction. Returns (n_windows, n_features)."""
    return np.vstack([extract_window(w, sensor_cols) for w in windows])


def windows_from_dataframe(
    df: pd.DataFrame,
    sensor_cols: list[str],
    window_rows: int,
    label_col: str | None = "anomaly",
    step: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Slide a window of `window_rows` rows over df and extract features.

    Returns
    -------
    X : (n_windows, n_features)
    y : (n_windows,) int labels — 1 if majority of rows in window are anomalous,
        or None if label_col not present
    """
    if step is None:
        step = window_rows   # non-overlapping (tumbling)

    X_list, y_list = [], []
    n = len(df)
    for start in range(0, n - window_rows + 1, step):
        chunk = df.iloc[start : start + window_rows]
        X_list.append(extract_window(chunk, sensor_cols))
        if label_col and label_col in df.columns:
            majority = int((chunk[label_col].sum() / window_rows) >= 0.5)
            y_list.append(majority)

    if not X_list:
        return np.empty((0, len(sensor_cols) * N_STATS), dtype=np.float32), None

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int32) if y_list else None
    return X, y


def feature_names(sensor_cols: list[str]) -> list[str]:
    """Return ordered feature name strings for SHAP plots."""
    return [f"{col}__{stat}" for col in sensor_cols for stat in STAT_NAMES]
