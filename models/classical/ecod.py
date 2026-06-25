"""ECOD: Empirical Cumulative Outlier Detection.

Reference: Li et al., "ECOD: Unsupervised Outlier Detection Using Empirical
Cumulative Distribution Functions", IEEE TKDE 2022.

Key advantage: no contamination parameter required.
"""
from __future__ import annotations

import numpy as np
from pyod.models.ecod import ECOD as PyODECOD

from models.base import AnomalyDetector


class ECOD(AnomalyDetector):
    """ECOD anomaly detector backed by pyod.

    No contamination parameter is needed — ECOD estimates the tail
    probabilities directly from empirical CDFs, making it parameter-light
    compared to Isolation Forest or One-Class SVM.

    Parameters
    ----------
    n_jobs : int, default 1
        Number of parallel jobs for the underlying pyod ECOD estimator.
    """

    name = "ECOD"

    def __init__(self, n_jobs: int = 1) -> None:
        super().__init__()
        self.n_jobs = n_jobs
        self._model: PyODECOD | None = None

    def fit(self, X_normal: np.ndarray) -> "ECOD":
        """Fit ECOD on normal (non-anomalous) windows.

        Parameters
        ----------
        X_normal : ndarray of shape (n_samples, n_features)
            Training data containing only normal observations.

        Returns
        -------
        self
        """
        X_normal = np.asarray(X_normal, dtype=np.float32)
        if X_normal.ndim == 1:
            X_normal = X_normal.reshape(1, -1)

        self._model = PyODECOD(n_jobs=self.n_jobs)
        self._model.fit(X_normal)

        self.n_features_in_ = X_normal.shape[1]
        self._is_fitted = True

        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores for each sample.

        Uses pyod's decision_function which already returns scores where
        higher values indicate greater outlyingness.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Higher values indicate more anomalous samples.
        """
        self._check_fitted()
        X = self._validate_input(X)
        return self._model.decision_function(X)
