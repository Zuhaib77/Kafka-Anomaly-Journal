"""
Weighted majority-vote ensemble across all fitted detectors.

Supports both hard voting (majority of binary predictions) and soft voting
(average of normalised anomaly scores).
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from models.base import AnomalyDetector


class EnsembleDetector(AnomalyDetector):
    """
    Combines predictions from multiple AnomalyDetector instances.

    Voting modes:
      'hard'  — majority vote on binary predictions
      'soft'  — average of min-max normalised anomaly scores, then threshold
      'weighted_hard' — weighted majority vote (weight per detector)
    """

    name = "Ensemble"

    def __init__(
        self,
        detectors: list[AnomalyDetector] | None = None,
        weights: list[float] | None = None,
        mode: str = "soft",
    ):
        super().__init__()
        self._detectors: list[AnomalyDetector] = detectors or []
        self._weights = weights
        self.mode = mode

    def add(self, detector: AnomalyDetector, weight: float = 1.0):
        self._detectors.append(detector)
        if self._weights is None:
            self._weights = [1.0] * (len(self._detectors) - 1)
        self._weights.append(weight)
        return self

    def fit(self, X: np.ndarray) -> "EnsembleDetector":
        if not self._detectors:
            raise ValueError("No detectors added to ensemble.")
        # Ensemble assumes individual detectors are already fitted.
        # Just validate and set metadata.
        self.n_features_in_ = X.shape[1]
        if self._weights is None:
            self._weights = [1.0] * len(self._detectors)
        self._is_fitted = True
        self.set_threshold_percentile(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=np.float32)

        all_scores = []
        for det in self._detectors:
            try:
                s = det.score_samples(X)
                # Min-max normalise to [0, 1]
                mn, mx = s.min(), s.max()
                if mx - mn > 1e-9:
                    s = (s - mn) / (mx - mn)
                else:
                    s = np.zeros_like(s)
                all_scores.append(s)
            except Exception:
                continue

        if not all_scores:
            return np.zeros(X.shape[0], dtype=np.float32)

        weights = np.array(self._weights[: len(all_scores)], dtype=float)
        weights /= weights.sum()

        return np.average(np.vstack(all_scores), axis=0, weights=weights)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=np.float32)

        if self.mode == "hard":
            preds = np.vstack([det.predict(X) for det in self._detectors])
            weights = np.array(self._weights, dtype=float)
            weighted_sum = (preds * weights[:, None]).sum(axis=0)
            return (weighted_sum >= weights.sum() / 2).astype(int)

        # soft / weighted_hard — use normalised score ensemble
        scores = self.score_samples(X)
        return (scores >= self.threshold_).astype(int)

    @classmethod
    def from_saved_models(
        cls,
        model_dir: str | Path,
        dataset_name: str,
        window_sec: int,
        detector_names: list[str],
        weights: list[float] | None = None,
    ) -> "EnsembleDetector":
        """Load pre-trained detectors and build an ensemble."""
        model_dir = Path(model_dir)
        detectors = []
        for name in detector_names:
            path = model_dir / f"{dataset_name}_{name}_W{window_sec}.pkl"
            if path.exists():
                detectors.append(AnomalyDetector.load(path))
        if not detectors:
            raise FileNotFoundError(f"No models found in {model_dir} for {detector_names}")
        return cls(detectors=detectors, weights=weights)
