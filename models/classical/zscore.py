"""Per-feature Z-score anomaly detector (no sklearn dependency)."""
from __future__ import annotations

import numpy as np

from models.base import AnomalyDetector


class ZScoreAnomalyDetector(AnomalyDetector):
    """
    Anomaly detector based on per-feature Z-scores.

    The anomaly score for a sample is the maximum absolute Z-score
    across all features, so a single outlier feature is enough to
    flag the sample as anomalous.
    """

    name: str = "ZScore"

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        # Small constant added to std to avoid division by zero.
        self.eps = eps
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    # ── Core interface ────────────────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "ZScoreAnomalyDetector":
        """
        Compute per-feature mean and std from normal windows.

        Sets self._mean, self._std, n_features_in_, _is_fitted, and
        threshold_ (99th percentile of scores on X_normal).
        """
        X_normal = self._validate_input(X_normal)
        self._mean = X_normal.mean(axis=0)          # shape (n_features,)
        self._std = X_normal.std(axis=0)             # shape (n_features,)
        self.n_features_in_ = X_normal.shape[1]
        self._is_fitted = True
        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return the maximum absolute Z-score across features for each sample.

        Shape: (n,).
        """
        self._check_fitted()
        X = self._validate_input(X)
        z = np.abs((X - self._mean) / (self._std + self.eps))  # (n, n_features)
        return z.max(axis=1)                                    # (n,)

    # ── Optuna hyper-parameter interface ─────────────────────────────────

    def get_params(self) -> dict:
        """Return current hyper-parameters (compatible with Optuna trials)."""
        return {"eps": self.eps}

    def set_params(self, **params) -> "ZScoreAnomalyDetector":
        """
        Set hyper-parameters and reset the fitted state.

        fit() must be called again after set_params().
        """
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for {self.name}.")
            setattr(self, key, value)

        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        self._mean = None
        self._std = None
        return self
