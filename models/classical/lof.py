"""Local Outlier Factor anomaly detector (novelty mode)."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from models.base import AnomalyDetector


class LOFDetector(AnomalyDetector):
    """
    Anomaly detector backed by sklearn LocalOutlierFactor in novelty=True mode,
    which allows scoring new (unseen) samples after fitting on normal data.
    """

    name: str = "LOF"

    def __init__(
        self,
        n_neighbors: int = 20,
        algorithm: str = "auto",
        leaf_size: int = 30,
        metric: str = "minkowski",
        p: int = 2,
        contamination: float = 0.1,
        n_jobs: int = -1,
    ):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.metric = metric
        self.p = p
        self.contamination = contamination
        self.n_jobs = n_jobs

        self._model: LocalOutlierFactor | None = None

    # ── Core interface ────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> "LOFDetector":
        """Fit on normal (non-anomalous) windows and set the 99th-percentile threshold."""
        X = self._validate_input(X)

        self._model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            algorithm=self.algorithm,
            leaf_size=self.leaf_size,
            metric=self.metric,
            p=self.p,
            contamination=self.contamination,
            novelty=True,
            n_jobs=self.n_jobs,
        )
        self._model.fit(X)

        self.n_features_in_ = X.shape[1]
        self._is_fitted = True

        self.set_threshold_percentile(X, percentile=99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores — higher values indicate more anomalous samples.

        Negates decision_function output (which is positive for inliers,
        negative for outliers) so that the sign convention is consistent
        with the rest of the framework (higher = more anomalous).
        """
        self._check_fitted()
        X = self._validate_input(X)
        return -self._model.decision_function(X)

    # ── Optuna hyper-parameter interface ─────────────────────────────────

    def get_params(self) -> dict:
        """Return constructor parameters (used by Optuna trials)."""
        return {
            "n_neighbors": self.n_neighbors,
            "algorithm": self.algorithm,
            "leaf_size": self.leaf_size,
            "metric": self.metric,
            "p": self.p,
            "contamination": self.contamination,
            "n_jobs": self.n_jobs,
        }

    def set_params(self, **params) -> "LOFDetector":
        """Set constructor parameters in-place (used by Optuna trials)."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"LOFDetector has no parameter '{key}'")
            setattr(self, key, value)
        return self
