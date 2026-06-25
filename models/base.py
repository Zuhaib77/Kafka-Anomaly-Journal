"""Abstract base class for all anomaly detectors."""
from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class AnomalyDetector(ABC):
    """
    Common interface for all detectors.

    Workflow:
        detector.fit(X_normal)           # X_normal: (n_samples, n_features) all normal
        labels  = detector.predict(X)    # 0 = normal, 1 = anomaly
        scores  = detector.score_samples(X)  # higher = more anomalous
    """

    name: str = "BaseDetector"

    def __init__(self):
        self.n_features_in_: int | None = None
        self.threshold_: float | None = None
        self._is_fitted: bool = False

    # ── Core interface ────────────────────────────────────────────────────

    @abstractmethod
    def fit(self, X: np.ndarray) -> "AnomalyDetector":
        """Fit detector on normal (non-anomalous) windows."""

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores; higher = more anomalous. Shape: (n,)."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary labels using self.threshold_. Shape: (n,)."""
        self._check_fitted()
        scores = self.score_samples(X)
        return (scores >= self.threshold_).astype(int)

    # ── Threshold helpers ────────────────────────────────────────────────

    def set_threshold_percentile(self, X_normal: np.ndarray, percentile: float = 99.0):
        """Set threshold at given percentile of anomaly scores on normal data."""
        scores = self.score_samples(X_normal)
        self.threshold_ = float(np.percentile(scores, percentile))
        return self

    def adapt_threshold(self, X_normal_few: np.ndarray, percentile: float = 95.0):
        """
        Track-C few-shot adaptation: refit threshold on a handful of normal
        windows from the target domain, without retraining the model.
        """
        self.set_threshold_percentile(X_normal_few, percentile)
        return self

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "AnomalyDetector":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ── Validation helpers ───────────────────────────────────────────────

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} is not fitted. Call fit() first.")

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.n_features_in_ is not None and X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"{self.name}: expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        return X

    def __repr__(self) -> str:
        fitted = "fitted" if self._is_fitted else "unfitted"
        return f"{self.name}({fitted}, n_features={self.n_features_in_})"
