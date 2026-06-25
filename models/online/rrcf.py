"""Robust Random Cut Forest (RRCF) streaming anomaly detector."""
from __future__ import annotations

import numpy as np
import rrcf

from models.base import AnomalyDetector


class RRCFDetector(AnomalyDetector):
    """
    Robust Random Cut Forest (RRCF) anomaly detector.

    Uses the rrcf library to maintain a forest of Robust Random Cut Trees.
    Anomaly scores are based on Collusive Displacement (CoDisp): the expected
    decrease in model complexity (sum of depth-weighted co-displacements)
    when a point is removed. Higher CoDisp indicates a stronger anomaly.

    Reference:
        Guha, S., Mishra, N., Roy, G. and Schrijvers, O. (2016).
        "Robust random cut forest based anomaly detection on streams."
        ICML 2016.

    Online scoring: each sample is temporarily inserted, CoDisp is measured,
    then the sample is removed -- the forest structure is not permanently
    modified by score_samples, keeping the model stationary for evaluation.
    """

    name: str = "RRCF"

    def __init__(
        self,
        num_trees: int = 100,
        shingle_size: int | None = None,
        tree_size: int = 256,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.num_trees = num_trees
        self.shingle_size = shingle_size  # overrides auto-compute if set
        self.tree_size = tree_size
        self.random_state = random_state

        self._forest: list[rrcf.RCTree] = []
        self._shingle_size: int = 1
        self._point_index: int = 0

    # ── AnomalyDetector interface ────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "RRCFDetector":
        """
        Build the RRCF forest from X_normal.

        All normal samples are inserted into each tree. The effective
        shingle_size is min(8, n_features // 2) unless overridden at
        construction time.

        Parameters
        ----------
        X_normal : ndarray of shape (n_samples, n_features)
            Normal (non-anomalous) training data.
        """
        X_normal = np.asarray(X_normal, dtype=np.float32)
        if X_normal.ndim == 1:
            X_normal = X_normal.reshape(1, -1)

        n_samples, n_features = X_normal.shape
        self.n_features_in_ = n_features

        # Determine shingle size
        if self.shingle_size is not None:
            self._shingle_size = max(1, self.shingle_size)
        else:
            self._shingle_size = max(1, min(8, n_features // 2))

        rng = np.random.RandomState(self.random_state)

        self._forest = []
        self._point_index = 0

        for _ in range(self.num_trees):
            tree = rrcf.RCTree()
            self._forest.append(tree)

        # Insert all training samples into every tree
        for i, x in enumerate(X_normal):
            point = x.tolist()
            for tree in self._forest:
                # Limit tree size to avoid unbounded growth
                if len(tree.leaves) > self.tree_size:
                    # Remove the oldest leaf (lowest index key)
                    oldest = min(tree.leaves.keys())
                    tree.forget_point(oldest)
                tree.insert_point(point, index=self._point_index)
            self._point_index += 1

        self._is_fitted = True
        self._X_train = X_normal  # stored for save/load (RCTree is not picklable)

        # Set threshold at 99th percentile of training scores
        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for each sample using CoDisp.

        Each sample is temporarily inserted into every tree, its average
        CoDisp is recorded, then it is removed. This preserves the trained
        forest state while still reflecting how anomalous the sample is.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        scores : ndarray of shape (n_samples,), dtype float32
            Higher values indicate greater anomaly likelihood.
        """
        self._check_fitted()
        X = self._validate_input(X)

        scores = np.empty(len(X), dtype=np.float32)

        for i, x in enumerate(X):
            point = x.tolist()
            total_codisp = 0.0
            key = self._point_index  # temporary unique key

            for tree in self._forest:
                # Temporarily manage tree size
                evicted_point = None
                evicted_key = None
                if len(tree.leaves) > self.tree_size:
                    evicted_key = min(tree.leaves.keys())
                    evicted_point = list(tree.leaves[evicted_key].x)
                    tree.forget_point(evicted_key)

                tree.insert_point(point, index=key)
                codisp = tree.codisp(key)
                total_codisp += codisp
                tree.forget_point(key)

                # Restore evicted point if any
                if evicted_key is not None and evicted_point is not None:
                    tree.insert_point(evicted_point, index=evicted_key)

            scores[i] = float(total_codisp / self.num_trees)
            self._point_index += 1

        return scores

    # ── Params helpers ───────────────────────────────────────────────────

    def get_params(self) -> dict:
        return {
            "num_trees": self.num_trees,
            "shingle_size": self.shingle_size,
            "tree_size": self.tree_size,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "RRCFDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"{self.name}: unknown parameter '{key}'")
            setattr(self, key, value)
        self._forest = []
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        self._point_index = 0
        return self

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path) -> None:
        """Save by storing training data + hyperparameters (RCTree is not picklable)."""
        import pickle
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_trees":      self.num_trees,
            "shingle_size":   self.shingle_size,
            "tree_size":      self.tree_size,
            "random_state":   self.random_state,
            "n_features_in_": self.n_features_in_,
            "threshold_":     self.threshold_,
            "_X_train":       getattr(self, "_X_train", None),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path) -> "RRCFDetector":
        """Restore from saved payload, rebuilding the forest from stored training data."""
        import pickle
        from pathlib import Path
        with open(Path(path), "rb") as f:
            payload = pickle.load(f)
        det = cls(
            num_trees=payload["num_trees"],
            shingle_size=payload["shingle_size"],
            tree_size=payload["tree_size"],
            random_state=payload["random_state"],
        )
        X_train = payload.get("_X_train")
        if X_train is not None:
            det.fit(X_train)
        det.threshold_ = payload["threshold_"]
        return det
