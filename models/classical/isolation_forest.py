"""Isolation Forest anomaly detector wrapper for streaming IIoT anomaly detection."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest as _IsolationForest

from models.base import AnomalyDetector


class IsolationForestDetector(AnomalyDetector):
    """
    Isolation Forest anomaly detector.

    Wraps sklearn IsolationForest with the AnomalyDetector interface.
    Anomaly scores are positive: higher values indicate greater anomaly severity.
    """

    name: str = "IF"

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: str | int | float = "auto",
        contamination: float = 0.05,
        max_features: float = 1.0,
        bootstrap: bool = False,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state

        self._model: _IsolationForest = self._build_model()

    # ── Internal helpers ─────────────────────────────────────────────────

    def _build_model(self) -> _IsolationForest:
        return _IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    # ── AnomalyDetector interface ────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "IsolationForestDetector":
        """Fit on normal windows and set threshold at the 99th percentile."""
        X_normal = np.asarray(X_normal, dtype=np.float32)
        if X_normal.ndim == 1:
            X_normal = X_normal.reshape(1, -1)

        self._model = self._build_model()
        self._model.fit(X_normal)

        self.n_features_in_ = X_normal.shape[1]
        self._is_fitted = True

        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores as positive values.

        sklearn decision_function returns negative scores for anomalies
        (more negative = more anomalous). We negate so that higher values
        indicate greater anomaly severity, consistent with AnomalyDetector
        interface.
        """
        self._check_fitted()
        X = self._validate_input(X)
        return -self._model.decision_function(X).astype(np.float32)

    # ── Optuna compatibility ─────────────────────────────────────────────

    def get_params(self) -> dict:
        """Return constructor parameters for Optuna trial serialization."""
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "max_features": self.max_features,
            "bootstrap": self.bootstrap,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "IsolationForestDetector":
        """Set parameters from an Optuna trial suggestion dict."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"{self.name}: unknown parameter '{key}'")
            setattr(self, key, value)
        # Rebuild unfitted model with updated hyperparameters
        self._model = self._build_model()
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        return self
