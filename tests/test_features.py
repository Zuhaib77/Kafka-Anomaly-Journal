"""
Unit tests for pipeline/features.py

Run with:
    pytest tests/test_features.py -v
"""
import sys
from pathlib import Path

# Allow running from repo root without an editable install
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from pipeline.features import extract_window, windows_from_dataframe
from pipeline.config import N_STATS, SKAB_CHANNELS


# ── Fixtures ──────────────────────────────────────────────────────────────────

SKAB_N_CHANNELS = len(SKAB_CHANNELS)   # 8
PUMP_N_CHANNELS = 52


def _make_skab_df(n_rows: int, seed: int = 0) -> pd.DataFrame:
    """Random DataFrame with the 8 SKAB sensor columns."""
    rng = np.random.default_rng(seed)
    data = {col: rng.standard_normal(n_rows) for col in SKAB_CHANNELS}
    return pd.DataFrame(data)


def _make_pump_df(n_rows: int, seed: int = 0) -> pd.DataFrame:
    """Random DataFrame with 52 generic sensor columns."""
    rng = np.random.default_rng(seed)
    cols = [f"sensor_{i:02d}" for i in range(PUMP_N_CHANNELS)]
    data = {col: rng.standard_normal(n_rows) for col in cols}
    return pd.DataFrame(data)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestExtractWindow:
    """Single-window feature extraction."""

    def test_extract_window_shape(self):
        """30-row SKAB window -> feature vector of length 8 * 11 = 88."""
        df = _make_skab_df(n_rows=30)
        feats = extract_window(df, SKAB_CHANNELS)

        expected_len = SKAB_N_CHANNELS * N_STATS  # 8 * 11 = 88
        assert feats.shape == (expected_len,), (
            f"Expected shape ({expected_len},), got {feats.shape}"
        )

    def test_extract_window_values(self):
        """All-ones signal -> mean=1, std~0, min=1, max=1."""
        sensor_cols = ["s0"]
        df = pd.DataFrame({"s0": np.ones(30)})
        feats = extract_window(df, sensor_cols)

        # stat order: mean, std, min, max, median, iqr, skew, kurt, autocorr, dom_freq, rms
        mean_val   = feats[0]
        std_val    = feats[1]
        min_val    = feats[2]
        max_val    = feats[3]

        assert mean_val == pytest.approx(1.0, abs=1e-5), f"mean={mean_val}"
        assert std_val  == pytest.approx(0.0, abs=1e-4), f"std={std_val}"
        assert min_val  == pytest.approx(1.0, abs=1e-5), f"min={min_val}"
        assert max_val  == pytest.approx(1.0, abs=1e-5), f"max={max_val}"

    def test_extract_window_dtype(self):
        """Output must be float32."""
        df = _make_skab_df(n_rows=30)
        feats = extract_window(df, SKAB_CHANNELS)
        assert feats.dtype == np.float32, f"Expected float32, got {feats.dtype}"

    def test_extract_window_empty(self):
        """Empty window returns zero vector of correct length."""
        df = _make_skab_df(n_rows=0)
        feats = extract_window(df, SKAB_CHANNELS)
        assert feats.shape == (SKAB_N_CHANNELS * N_STATS,)
        assert np.all(feats == 0.0)


class TestWindowsFromDataframe:
    """Sliding window extraction over a full DataFrame."""

    def test_windows_from_dataframe(self):
        """300-row df, window=30, step=30 -> exactly 10 non-overlapping windows."""
        df = _make_skab_df(n_rows=300)
        X, y = windows_from_dataframe(df, SKAB_CHANNELS, window_rows=30)

        assert X.shape == (10, SKAB_N_CHANNELS * N_STATS), (
            f"Expected (10, 88), got {X.shape}"
        )

    def test_windows_with_labels(self):
        """Rows 150-179 marked anomalous -> window index 5 (rows 150-179) should be y=1."""
        df = _make_skab_df(n_rows=300)
        df["anomaly"] = 0
        df.loc[150:179, "anomaly"] = 1  # window 5 is rows 150-179 inclusive

        X, y = windows_from_dataframe(df, SKAB_CHANNELS, window_rows=30, label_col="anomaly")

        assert y is not None, "Labels should not be None when anomaly column exists"
        assert y[5] == 1, (
            f"Window 5 covers rows 150-179 (all anomalous); expected y[5]=1, got y[5]={y[5]}"
        )
        # windows outside the anomaly range should be normal
        assert y[0] == 0, f"Expected y[0]=0 (normal window), got {y[0]}"
        assert y[9] == 0, f"Expected y[9]=0 (normal window), got {y[9]}"

    def test_windows_no_label_col(self):
        """When the label column is absent, y should be None."""
        df = _make_skab_df(n_rows=60)
        X, y = windows_from_dataframe(df, SKAB_CHANNELS, window_rows=30, label_col="anomaly")
        assert y is None, "y should be None when label_col is not in df"

    def test_windows_count_non_exact_multiple(self):
        """310-row df with window=30 and default step=30 -> floor(310/30)=10 windows."""
        df = _make_skab_df(n_rows=310)
        X, y = windows_from_dataframe(df, SKAB_CHANNELS, window_rows=30)
        assert X.shape[0] == 10, f"Expected 10 windows, got {X.shape[0]}"


class TestPumpFeatureShape:
    """Pump sensor dataset has 52 sensor columns."""

    def test_pump_feature_shape(self):
        """52-channel df, window_rows=1 -> feature vector of shape (1, 52*11)."""
        pump_cols = [f"sensor_{i:02d}" for i in range(PUMP_N_CHANNELS)]
        df = _make_pump_df(n_rows=1)

        X, _ = windows_from_dataframe(df, pump_cols, window_rows=1, label_col=None)

        expected_features = PUMP_N_CHANNELS * N_STATS  # 52 * 11 = 572
        assert X.shape == (1, expected_features), (
            f"Expected (1, {expected_features}), got {X.shape}"
        )
