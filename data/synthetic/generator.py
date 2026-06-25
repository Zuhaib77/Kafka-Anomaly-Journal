"""
Synthetic multivariate time-series generator for Track B (zero-shot transfer).

Generates normal AR(1) processes plus four anomaly types:
  spike, burst, drift, level shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.features import windows_from_dataframe


# ---------------------------------------------------------------------------
# 1. Normal data
# ---------------------------------------------------------------------------

def generate_normal(
    n_samples: int,
    n_channels: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a multivariate normal time series via independent AR(1) processes
    with random cross-correlations added post-hoc.

    Parameters
    ----------
    n_samples  : number of time steps
    n_channels : number of sensor channels
    seed       : random seed for reproducibility

    Returns
    -------
    np.ndarray of shape (n_samples, n_channels), dtype float64
    """
    rng = np.random.default_rng(seed)

    # Per-channel AR(1) parameters
    ar_coefs = rng.uniform(0.3, 0.8, size=n_channels)
    sigmas   = rng.uniform(0.5, 2.0, size=n_channels)

    data = np.zeros((n_samples, n_channels))
    for c in range(n_channels):
        x = np.zeros(n_samples)
        x[0] = rng.normal(0.0, sigmas[c])
        for t in range(1, n_samples):
            x[t] = ar_coefs[c] * x[t - 1] + rng.normal(0.0, sigmas[c])
        data[:, c] = x

    # Add mild random cross-correlations post-hoc by mixing channels
    # Use a random lower-triangular mixing matrix (close to identity)
    mix = np.eye(n_channels)
    for i in range(1, n_channels):
        j = rng.integers(0, i)
        mix[i, j] = rng.uniform(-0.25, 0.25)
    data = data @ mix.T

    return data


# ---------------------------------------------------------------------------
# 2. Anomaly injection
# ---------------------------------------------------------------------------

def inject_anomalies(
    data: np.ndarray,
    anomaly_rate: float = 0.35,
    anomaly_types: tuple[str, ...] = ("spike", "burst", "drift", "level"),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject anomalies into a copy of `data` and return binary labels.

    Parameters
    ----------
    data          : shape (n_samples, n_channels)
    anomaly_rate  : target fraction of anomalous rows (0 < rate < 1)
    anomaly_types : subset of {"spike", "burst", "drift", "level"}

    Returns
    -------
    data_out : np.ndarray (n_samples, n_channels) — modified copy
    labels   : np.ndarray (n_samples,) int32 — 1 = anomalous
    """
    rng = np.random.default_rng(int(data.sum()) & 0xFFFFFFFF)

    n_samples, n_channels = data.shape
    out    = data.copy()
    labels = np.zeros(n_samples, dtype=np.int32)

    # Per-channel std for scaling spike magnitude
    channel_std = out.std(axis=0) + 1e-9

    # We want ~anomaly_rate fraction of rows flagged.
    # Distribute budget equally across requested types.
    n_types = len(anomaly_types)
    target_anomalous_rows = int(n_samples * anomaly_rate)
    budget_per_type = max(1, target_anomalous_rows // n_types)

    for atype in anomaly_types:
        if atype == "spike":
            # Each spike event marks one row.  Inject budget_per_type spikes.
            n_spikes = budget_per_type
            spike_ts = rng.choice(n_samples, size=n_spikes, replace=False)
            for t in sorted(spike_ts):
                c = rng.integers(0, n_channels)
                out[t, c] += rng.normal(0.0, 1.0) * 10 * channel_std[c]
                labels[t] = 1

        elif atype == "burst":
            # Each burst is a contiguous segment 5-30 rows with variance × 5.
            # Inject bursts until budget is consumed.
            rows_used = 0
            attempts  = 0
            while rows_used < budget_per_type and attempts < 1000:
                attempts += 1
                seg_len = int(rng.integers(5, 31))
                start   = int(rng.integers(0, max(1, n_samples - seg_len)))
                end     = start + seg_len
                c       = rng.integers(0, n_channels)
                noise   = rng.normal(0.0, channel_std[c] * np.sqrt(5), size=seg_len)
                out[start:end, c] += noise
                labels[start:end] = 1
                rows_used += seg_len

        elif atype == "drift":
            # Linear trend added to one channel for a random duration.
            rows_used = 0
            attempts  = 0
            while rows_used < budget_per_type and attempts < 1000:
                attempts += 1
                dur   = int(rng.integers(10, min(200, n_samples // 4) + 1))
                start = int(rng.integers(0, max(1, n_samples - dur)))
                end   = start + dur
                c     = rng.integers(0, n_channels)
                slope = rng.uniform(-1.0, 1.0) * channel_std[c]
                trend = np.linspace(0, slope * dur, dur)
                out[start:end, c] += trend
                labels[start:end] = 1
                rows_used += dur

        elif atype == "level":
            # Step change in mean for a random duration.
            rows_used = 0
            attempts  = 0
            while rows_used < budget_per_type and attempts < 1000:
                attempts += 1
                dur   = int(rng.integers(10, min(200, n_samples // 4) + 1))
                start = int(rng.integers(0, max(1, n_samples - dur)))
                end   = start + dur
                c     = rng.integers(0, n_channels)
                shift = rng.uniform(3.0, 6.0) * channel_std[c] * rng.choice([-1, 1])
                out[start:end, c] += shift
                labels[start:end] = 1
                rows_used += dur

    return out, labels


# ---------------------------------------------------------------------------
# 3. Full dataset generator
# ---------------------------------------------------------------------------

def generate_dataset(
    n_samples: int = 10_000,
    n_channels: int = 8,
    anomaly_rate: float = 0.35,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a complete synthetic dataset.

    Parameters
    ----------
    n_samples    : number of time steps in each array
    n_channels   : number of sensor channels
    anomaly_rate : target anomaly prevalence
    seed         : random seed

    Returns
    -------
    X_normal           : (n_samples, n_channels)  — pure normal data
    X_with_anomalies   : (n_samples, n_channels)  — normal + injected anomalies
    y                  : (n_samples,) int32 labels — 1 = anomalous
    """
    X_normal = generate_normal(n_samples, n_channels, seed=seed)
    X_with_anomalies, y = inject_anomalies(
        X_normal,
        anomaly_rate=anomaly_rate,
        anomaly_types=("spike", "burst", "drift", "level"),
    )
    return X_normal, X_with_anomalies, y


# ---------------------------------------------------------------------------
# 4. Windowed feature-extracted dataset
# ---------------------------------------------------------------------------

def generate_windowed(
    n_channels: int = 8,
    window_rows: int = 30,
    n_windows: int = 5_000,
    anomaly_rate: float = 0.35,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience wrapper that returns feature-extracted windows.

    Generates enough raw samples to produce at least `n_windows` non-overlapping
    windows, then applies `windows_from_dataframe` from pipeline.features.

    Parameters
    ----------
    n_channels   : number of sensor channels
    window_rows  : rows per window (tumbling, non-overlapping)
    n_windows    : approximate number of windows to produce
    anomaly_rate : target anomaly prevalence in labels
    seed         : random seed

    Returns
    -------
    X_normal_windows : (n_windows_normal, n_features)  feature matrix, all-normal
    X_test_windows   : (n_windows_test,  n_features)   feature matrix with anomalies
    y_test           : (n_windows_test,) int32 labels  — 1 = anomalous window
    """
    # Ensure we have enough rows for the desired number of windows
    n_samples = n_windows * window_rows

    X_normal, X_with_anomalies, y_raw = generate_dataset(
        n_samples=n_samples,
        n_channels=n_channels,
        anomaly_rate=anomaly_rate,
        seed=seed,
    )

    sensor_cols = [f"ch{i}" for i in range(n_channels)]

    # Build DataFrames for windows_from_dataframe
    df_normal = pd.DataFrame(X_normal, columns=sensor_cols)
    # No label column for normal data
    X_normal_windows, _ = windows_from_dataframe(
        df_normal,
        sensor_cols=sensor_cols,
        window_rows=window_rows,
        label_col=None,
    )

    df_test = pd.DataFrame(X_with_anomalies, columns=sensor_cols)
    df_test["anomaly"] = y_raw
    X_test_windows, y_test = windows_from_dataframe(
        df_test,
        sensor_cols=sensor_cols,
        window_rows=window_rows,
        label_col="anomaly",
    )

    y_test = y_test.astype(np.int32) if y_test is not None else np.zeros(
        len(X_test_windows), dtype=np.int32
    )

    return X_normal_windows, X_test_windows, y_test
