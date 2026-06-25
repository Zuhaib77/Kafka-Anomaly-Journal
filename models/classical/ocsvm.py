"""One-Class SVM anomaly detector."""
from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from models.base import AnomalyDetector


class OCSVMAnomalyDetector(AnomalyDetector):
    """
    Anomaly detector backed by sklearn.svm.OneClassSVM.

    Anomaly score is the negated decision_function value so that
    higher scores correspond to more anomalous samples (consistent
    with the AnomalyDetector contract).
    """

    name: str = "OCSVM"

    def __init__(
        self,
        kernel: str = "rbf",
        nu: float = 0.1,
        gamma: str | float = "scale",
    ):
        super().__init__()
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self._model: OneClassSVM = OneClassSVM(
            kernel=self.kernel,
            nu=self.nu,
            gamma=self.gamma,
        )

    # ── Core interface ────────────────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "OCSVMAnomalyDetector":
        """Fit on normal windows and set threshold at the 99th percentile."""
        X_normal = self._validate_input(X_normal)
        self._model.fit(X_normal)
        self.n_features_in_ = X_normal.shape[1]
        self._is_fitted = True
        self.set_threshold_percentile(X_normal, 99.0)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores for each sample.

        Score = -decision_function(X), so higher means more anomalous.
        Shape: (n,).
        """
        self._check_fitted()
        X = self._validate_input(X)
        return -self._model.decision_function(X)

    # ── Optuna hyper-parameter interface ─────────────────────────────────

    def get_params(self) -> dict:
        """Return current hyper-parameters (compatible with Optuna trials)."""
        return {
            "kernel": self.kernel,
            "nu": self.nu,
            "gamma": self.gamma,
        }

    def set_params(self, **params) -> "OCSVMAnomalyDetector":
        """
        Set hyper-parameters and rebuild the internal sklearn model.

        Calling set_params() resets the fitted state so that fit() must
        be called again before scoring.
        """
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for {self.name}.")
            setattr(self, key, value)

        self._model = OneClassSVM(
            kernel=self.kernel,
            nu=self.nu,
            gamma=self.gamma,
        )
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        return self
