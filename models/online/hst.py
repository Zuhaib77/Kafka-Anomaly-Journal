"""Half-Space Trees streaming anomaly detector (Tan et al. 2011)."""
from __future__ import annotations

import numpy as np

from models.base import AnomalyDetector


class HSTNode:
    """A single node in a Half-Space Tree."""

    __slots__ = ("feature", "split", "left", "right", "mass", "ref_mass")

    def __init__(self):
        self.feature: int = 0
        self.split: float = 0.0
        self.left: "HSTNode | None" = None
        self.right: "HSTNode | None" = None
        self.mass: int = 0       # current window mass
        self.ref_mass: int = 0   # reference window mass (used for scoring)


def _build_tree(
    X: np.ndarray,
    depth: int,
    max_depth: int,
    rng: np.random.RandomState,
    feat_min: np.ndarray,
    feat_max: np.ndarray,
) -> HSTNode:
    """Recursively build a Half-Space Tree node."""
    node = HSTNode()
    node.mass = len(X)
    node.ref_mass = len(X)

    if depth >= max_depth or len(X) == 0:
        return node

    # Pick a random feature whose range is non-degenerate
    n_features = feat_min.shape[0]
    feature_order = rng.permutation(n_features)
    chosen_feat = None
    for f in feature_order:
        if feat_max[f] > feat_min[f]:
            chosen_feat = f
            break

    if chosen_feat is None:
        return node

    node.feature = chosen_feat
    node.split = (feat_min[chosen_feat] + feat_max[chosen_feat]) / 2.0

    mask_left = X[:, chosen_feat] < node.split
    mask_right = ~mask_left

    left_max = feat_max.copy()
    left_max[chosen_feat] = node.split

    right_min = feat_min.copy()
    right_min[chosen_feat] = node.split

    node.left = _build_tree(
        X[mask_left], depth + 1, max_depth, rng, feat_min.copy(), left_max
    )
    node.right = _build_tree(
        X[mask_right], depth + 1, max_depth, rng, right_min, feat_max.copy()
    )
    return node


def _score_sample(node: HSTNode, x: np.ndarray, depth: int) -> float:
    """Return the mass of the leaf that x falls into (deeper = smaller mass)."""
    if node.left is None and node.right is None:
        return float(node.ref_mass)
    if x[node.feature] < node.split:
        if node.left is not None:
            return _score_sample(node.left, x, depth + 1)
    else:
        if node.right is not None:
            return _score_sample(node.right, x, depth + 1)
    return float(node.ref_mass)


def _update_mass(node: HSTNode, x: np.ndarray):
    """Increment mass counters along the path x traverses."""
    node.mass += 1
    if node.left is None and node.right is None:
        return
    if x[node.feature] < node.split:
        if node.left is not None:
            _update_mass(node.left, x)
    else:
        if node.right is not None:
            _update_mass(node.right, x)


def _swap_and_reset(node: HSTNode):
    """Swap current mass into reference mass and reset current mass."""
    node.ref_mass = node.mass
    node.mass = 0
    if node.left is not None:
        _swap_and_reset(node.left)
    if node.right is not None:
        _swap_and_reset(node.right)


class HalfSpaceTreesDetector(AnomalyDetector):
    """
    Half-Space Trees (HST) streaming anomaly detector.

    Implements the algorithm from:
        Tan, S.C., Ting, K.M. and Liu, T.F. (2011).
        "Fast anomaly detection for streaming data."
        IJCAI 2011.

    The detector maintains n_trees random binary trees. Each tree partitions
    the feature space by recursively splitting on random features at the
    midpoint of the observed range. Anomaly scores are based on the mass
    (sample count) of the leaf cell a new point falls into: low mass implies
    a sparse region, hence higher anomaly likelihood.

    Online update: a sliding window of window_size samples is maintained.
    When the window fills, current masses are swapped to reference masses and
    current masses are reset, implementing the two-window scheme from the
    original paper.
    """

    name: str = "HST"

    def __init__(
        self,
        n_trees: int = 25,
        max_depth: int = 15,
        window_size: int = 250,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.window_size = window_size
        self.random_state = random_state

        self._trees: list[HSTNode] = []
        self._window_count: int = 0

    # ── AnomalyDetector interface ────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "HalfSpaceTreesDetector":
        """
        Build the initial HST forest from X_normal.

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

        feat_min = X_normal.min(axis=0)
        feat_max = X_normal.max(axis=0)

        # Add small epsilon to avoid degenerate zero-range features
        eps = 1e-6
        feat_max = np.where(feat_max == feat_min, feat_max + eps, feat_max)

        rng = np.random.RandomState(self.random_state)

        self._trees = []
        for _ in range(self.n_trees):
            # Each tree gets its own random subsample for initial mass
            idx = rng.choice(n_samples, size=min(self.window_size, n_samples), replace=False)
            X_sub = X_normal[idx]
            tree = _build_tree(X_sub, 0, self.max_depth, rng, feat_min.copy(), feat_max.copy())
            self._trees.append(tree)

        self._window_count = min(self.window_size, n_samples)
        self._is_fitted = True

        # Set threshold at 99th percentile of training scores
        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for each sample in X.

        Score = n_trees - average_mass_across_trees.
        Lower average mass means the sample falls in a sparse region,
        yielding a higher anomaly score consistent with the base interface.

        Also performs online update: each sample is inserted into the
        sliding window mass counts. When window_size is reached the
        reference/current mass swap is triggered.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        scores : ndarray of shape (n_samples,), dtype float32
        """
        self._check_fitted()
        X = self._validate_input(X)

        scores = np.empty(len(X), dtype=np.float32)

        for i, x in enumerate(X):
            # Compute score before updating masses (consistent with paper)
            total_mass = 0.0
            for tree in self._trees:
                total_mass += _score_sample(tree, x, 0)
            avg_mass = total_mass / self.n_trees
            scores[i] = float(self.n_trees) - avg_mass

            # Online update: increment current-window masses
            for tree in self._trees:
                _update_mass(tree, x)

            self._window_count += 1
            if self._window_count >= self.window_size:
                # Swap reference/current and reset current masses
                for tree in self._trees:
                    _swap_and_reset(tree)
                self._window_count = 0

        return scores

    # ── Params helpers ───────────────────────────────────────────────────

    def get_params(self) -> dict:
        return {
            "n_trees": self.n_trees,
            "max_depth": self.max_depth,
            "window_size": self.window_size,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "HalfSpaceTreesDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"{self.name}: unknown parameter '{key}'")
            setattr(self, key, value)
        self._trees = []
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        self._window_count = 0
        return self
