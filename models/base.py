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
        path = Path(path)
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
            # Plain dict payload — dispatch by type key.
            if isinstance(obj, dict) and obj.get("type") == "ensemble":
                from models.ensemble import EnsembleDetector
                return EnsembleDetector.load(path)
            if isinstance(obj, dict) and "num_trees" in obj:
                from models.online.rrcf import RRCFDetector
                return RRCFDetector.load(path)
            # Dispatch to subclass load() for models that need extra steps
            # (e.g. LSTM_AE which stores weights in a .pt sidecar).
            actual_cls = type(obj)
            if actual_cls is not cls and hasattr(actual_cls, "load"):
                subclass_load = actual_cls.__dict__.get("load")
                if subclass_load is not None:
                    return actual_cls.load(path)
            return obj
        except Exception as pickle_err:
            # File was saved with torch.save (AnomalyTransformer, TranAD).
            # Try torch.load and dispatch to the right subclass via class_name.
            try:
                import torch
                payload = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                raise pickle_err  # re-raise original error if torch also fails

            class_name = payload.get("class_name")
            if class_name == "AnomalyTransformerDetector":
                from models.deep.anomaly_transformer import AnomalyTransformerDetector
                return AnomalyTransformerDetector.load(path)
            elif class_name == "TranADDetector":
                from models.deep.tranad import TranADDetector
                return TranADDetector.load(path)
            # Legacy: infer class from payload keys (files saved before class_name was added)
            elif "lambda_" in payload:
                from models.deep.anomaly_transformer import AnomalyTransformerDetector
                return AnomalyTransformerDetector.load(path)
            elif "d_model" in payload:
                from models.deep.tranad import TranADDetector
                return TranADDetector.load(path)
            raise RuntimeError(
                f"Cannot determine detector class for torch-saved file: {path}"
            )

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
