"""LSTM Autoencoder for streaming IIoT anomaly detection.

Supports two input modes:
  - Feature mode: X shape (N, D) — pre-extracted statistical features.
  - Raw mode:     X shape (N, W, C) — raw sensor readings, W time steps, C channels.

In both modes the encoder processes the input as an LSTM sequence and
the decoder reconstructs it from the bottleneck hidden state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from models.base import AnomalyDetector
from pipeline.config import DEEP_HIDDEN_DIM, DEEP_N_LAYERS


class LSTMAEModel(nn.Module):
    """Inner PyTorch nn.Module: LSTM encoder→bottleneck→LSTM decoder."""

    def __init__(self, n_features: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=n_features,
            num_layers=1,
            batch_first=True,
        )
        self.reconstruction = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features) — seq_len=1 in feature mode, seq_len=W in raw mode.
        Returns:
            recon: same shape as x.
        """
        seq_len = x.size(1)
        _, (h_n, _) = self.encoder(x)              # h_n: (n_layers, batch, hidden_dim)
        last_hidden = h_n[-1]                       # (batch, hidden_dim)

        # Broadcast bottleneck across all decoder time steps
        dec_input = last_hidden.unsqueeze(1).expand(-1, seq_len, -1)  # (batch, seq_len, hidden_dim)
        dec_out, _ = self.decoder(dec_input)        # (batch, seq_len, n_features)
        recon = self.reconstruction(dec_out)        # (batch, seq_len, n_features)
        return recon


class LSTMAutoencoder(AnomalyDetector):
    """
    LSTM Autoencoder anomaly detector.

    Accepts either pre-extracted feature vectors (2D) or raw sensor windows (3D).
    Anomaly score = MSE reconstruction error (higher = more anomalous).
    """

    name: str = "LSTM_AE"

    def __init__(
        self,
        hidden_dim: int = DEEP_HIDDEN_DIM,
        n_layers: int = DEEP_N_LAYERS,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 64,
        patience: int = 10,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self._model: LSTMAEModel | None = None
        self._device: torch.device | None = None
        self._seq_len: int = 1
        self._n_channels: int = 0

    def _build_model(self, n_features: int, seq_len: int = 1) -> None:
        self._seq_len = seq_len
        self._n_channels = n_features
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = LSTMAEModel(
            n_features=n_features,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
        ).to(self._device)

    def _to_tensor(self, X: np.ndarray) -> Tuple[torch.Tensor, int, int]:
        """Convert input to (batch, seq_len, n_features) tensor.

        Returns (tensor, seq_len, n_features).
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            # Feature mode: (N, D) → (N, 1, D)
            t = torch.from_numpy(X).unsqueeze(1)
            return t, 1, X.shape[1]
        elif X.ndim == 3:
            # Raw mode: (N, W, C) — already correct shape
            t = torch.from_numpy(X)
            return t, X.shape[1], X.shape[2]
        else:
            raise ValueError(f"LSTM_AE expects 2D or 3D input, got shape {X.shape}")

    def fit(self, X_normal: np.ndarray) -> "LSTMAutoencoder":
        """Fit on normal windows. Accepts (N, D) or (N, W, C) input."""
        X_t, seq_len, n_features = self._to_tensor(X_normal)
        self._build_model(n_features, seq_len)
        self.n_features_in_ = n_features

        X_t = X_t.to(self._device)
        dataset = torch.utils.data.TensorDataset(X_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        best_loss = float("inf")
        patience_counter = 0
        best_state: dict = {}

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self._model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in self._model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state:
            self._model.load_state_dict({k: v.to(self._device) for k, v in best_state.items()})

        self._is_fitted = True
        # Use training data to set threshold (overridden by adapt_threshold at eval time)
        scores = self.score_samples(X_normal)
        self.set_threshold_percentile(scores.reshape(-1, 1), 99.0)
        return self

    def set_threshold_percentile(self, X: np.ndarray, percentile: float = 99.0) -> None:
        """Override: accept either raw data OR pre-computed 1D score array."""
        if X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1):
            # Already scores
            arr = np.ravel(X)
        else:
            arr = self.score_samples(X)
        self.threshold_ = float(np.percentile(arr, percentile))

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Compute MSE reconstruction error per sample. Higher = more anomalous."""
        self._check_fitted()
        X_t, seq_len, n_features = self._to_tensor(X)
        if n_features != self._n_channels:
            raise ValueError(
                f"LSTM_AE: expected {self._n_channels} features, got {n_features}"
            )
        X_t = X_t.to(self._device)

        self._model.eval()
        with torch.no_grad():
            recon = self._model(X_t)

        diff = (X_t - recon) ** 2           # (N, seq_len, n_features)
        scores = diff.mean(dim=(1, 2))      # (N,)
        return scores.cpu().numpy().astype(np.float32)

    def adapt_threshold(
        self, X_normal_few: np.ndarray, percentile: float = 95.0
    ) -> "LSTMAutoencoder":
        """Re-calibrate threshold on a held-out normal set (Track C / Track A val)."""
        scores = self.score_samples(X_normal_few)
        self.threshold_ = float(np.percentile(scores, percentile))
        return self

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save to <path> (pickle metadata) + <path>.pt (torch weights)."""
        import pickle

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        model_path = path.with_suffix(path.suffix + ".pt")
        if self._model is not None:
            torch.save(self._model.state_dict(), model_path)

        model_ref = self._model
        self._model = None
        try:
            with open(path, "wb") as f:
                pickle.dump(self, f)
        finally:
            self._model = model_ref

    @classmethod
    def load(cls, path: str | Path) -> "LSTMAutoencoder":
        """Load from <path> + <path>.pt sidecar."""
        import pickle

        path = Path(path)
        model_path = path.with_suffix(path.suffix + ".pt")

        with open(path, "rb") as f:
            detector: LSTMAutoencoder = pickle.load(f)

        if detector.n_features_in_ is not None and model_path.exists():
            detector._build_model(detector.n_features_in_, getattr(detector, "_seq_len", 1))
            state = torch.load(model_path, map_location=detector._device, weights_only=True)
            detector._model.load_state_dict(state)
            detector._model.eval()

        return detector
