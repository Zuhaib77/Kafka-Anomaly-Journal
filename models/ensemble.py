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
        self.n_features_in_ = X.shape[1]
        if self._weights is None:
            self._weights = [1.0] * len(self._detectors)

        # Store per-component score statistics so that score_samples() can
        # normalise consistently regardless of batch size.
        self._score_stats: list[tuple[float, float]] = []
        for det in self._detectors:
            try:
                s = det.score_samples(X)
                self._score_stats.append((float(s.min()), float(s.max())))
            except Exception:
                self._score_stats.append((0.0, 1.0))

        self._is_fitted = True
        self.set_threshold_percentile(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=np.float32)

        all_scores = []
        stats = getattr(self, "_score_stats", None)

        for i, det in enumerate(self._detectors):
            try:
                s = det.score_samples(X)
                # Normalise to [0, 1] using stored training-time stats so the
                # scale is consistent between threshold calibration and evaluation.
                if stats and i < len(stats):
                    mn, mx = stats[i]
                else:
                    mn, mx = s.min(), s.max()
                if mx - mn > 1e-9:
                    s = np.clip((s - mn) / (mx - mn), 0.0, 1.0)
                else:
                    s = np.full_like(s, 0.5)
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

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save a lightweight spec file (component paths + threshold).

        Does NOT embed the full component model weights; those stay in their
        own .pkl files.  Loading is therefore very fast and the ensemble file
        stays small.
        """
        import pickle as _pickle

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type":          "ensemble",
            "component_paths": [str(getattr(d, "_saved_path", "")) for d in self._detectors],
            "weights":       self._weights,
            "mode":          self.mode,
            "threshold_":    self.threshold_,
            "n_features_in_": self.n_features_in_,
            "_score_stats":  getattr(self, "_score_stats", None),
        }
        with open(path, "wb") as fh:
            _pickle.dump(payload, fh)

    @classmethod
    def load(cls, path: str | Path) -> "EnsembleDetector":
        import pickle as _pickle

        with open(Path(path), "rb") as fh:
            payload = _pickle.load(fh)

        if not isinstance(payload, dict) or payload.get("type") != "ensemble":
            raise ValueError(f"Not an ensemble spec file: {path}")

        detectors = []
        for cp in payload["component_paths"]:
            cp = Path(cp)
            if cp.exists():
                d = AnomalyDetector.load(cp)
                d._saved_path = str(cp)
                detectors.append(d)

        ens = cls(detectors=detectors, weights=payload["weights"], mode=payload["mode"])
        ens.threshold_     = payload["threshold_"]
        ens.n_features_in_ = payload["n_features_in_"]
        if payload.get("_score_stats") is not None:
            ens._score_stats = payload["_score_stats"]
        ens._is_fitted     = True
        return ens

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
                d = AnomalyDetector.load(path)
                d._saved_path = str(path)
                detectors.append(d)
        if not detectors:
            raise FileNotFoundError(f"No models found in {model_dir} for {detector_names}")
        return cls(detectors=detectors, weights=weights)
