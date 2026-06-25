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


def _extract_batch_vectorized(X3d: np.ndarray) -> np.ndarray:
    """
    Fully vectorized feature extraction from a 3-D array.

    Parameters
    ----------
    X3d : (n_windows, window_rows, n_channels)  — float64 or float32

    Returns
    -------
    (n_windows, n_channels * N_STATS)  — float32
    """
    n, W, C = X3d.shape
    out = np.empty((n, C * N_STATS), dtype=np.float32)

    mean     = X3d.mean(axis=1)                                   # (n, C)
    std_raw  = X3d.std(axis=1)                                    # (n, C) — no epsilon
    std      = std_raw + 1e-9
    mn       = X3d.min(axis=1)
    mx       = X3d.max(axis=1)
    med      = np.median(X3d, axis=1)
    q75      = np.percentile(X3d, 75, axis=1)
    q25      = np.percentile(X3d, 25, axis=1)
    iqr      = q75 - q25

    # skewness and kurtosis via moments; zero out for near-constant signals
    nonconstant = std_raw > 1e-6                                  # (n, C)
    z     = (X3d - mean[:, None, :]) / std[:, None, :]
    skew  = np.where(nonconstant, (z ** 3).mean(axis=1), 0.0)
    kurt  = np.where(nonconstant, (z ** 4).mean(axis=1) - 3.0, 0.0)

    # lag-1 autocorrelation via Pearson; zero out for near-constant signals
    x0    = X3d[:, :-1, :] - X3d[:, :-1, :].mean(axis=1, keepdims=True)
    x1    = X3d[:, 1:,  :] - X3d[:, 1:,  :].mean(axis=1, keepdims=True)
    num   = (x0 * x1).mean(axis=1)
    den   = (x0.std(axis=1) * x1.std(axis=1)) + 1e-9
    autocorr = np.where(nonconstant, np.clip(num / den, -1.0, 1.0), 0.0)

    # dominant FFT frequency (normalised index, skip DC bin)
    X_centered = X3d - mean[:, None, :]
    fft_mag = np.abs(np.fft.rfft(X_centered, axis=1))[:, 1:, :]  # skip DC
    if fft_mag.shape[1] > 0:
        dom_freq = (np.argmax(fft_mag, axis=1) + 1).astype(np.float32) / W
    else:
        dom_freq = np.zeros((n, C), dtype=np.float32)

    rms = np.sqrt((X3d ** 2).mean(axis=1))

    # Interleave stats: [mean, std, min, max, med, iqr, skew, kurt, ac, df, rms] × C
    stats = np.stack([mean, std, mn, mx, med, iqr, skew, kurt, autocorr, dom_freq, rms],
                     axis=2)  # (n, C, 11)
    # flatten to (n, C*11) in channel-major order to match extract_window
    out[:] = stats.reshape(n, C * N_STATS)
    return out.astype(np.float32)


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

    n = len(df)
    sensor_arr = np.nan_to_num(
        df[sensor_cols].to_numpy(dtype=np.float64),
        nan=0.0, posinf=0.0, neginf=0.0,
    )

    starts = np.arange(0, n - window_rows + 1, step)
    if len(starts) == 0:
        return np.empty((0, len(sensor_cols) * N_STATS), dtype=np.float32), None

    # Build (n_windows, window_rows, n_channels) view
    X3d = np.stack([sensor_arr[s:s + window_rows] for s in starts])
    X = _extract_batch_vectorized(X3d)

    y = None
    if label_col and label_col in df.columns:
        lbl_arr = df[label_col].to_numpy(dtype=np.float32)
        y = np.array(
            [(lbl_arr[s:s + window_rows].mean() >= 0.5) for s in starts],
            dtype=np.int32,
        )

    return X, y


def feature_names(sensor_cols: list[str]) -> list[str]:
    """Return ordered feature name strings for SHAP plots."""
    return [f"{col}__{stat}" for col in sensor_cols for stat in STAT_NAMES]
