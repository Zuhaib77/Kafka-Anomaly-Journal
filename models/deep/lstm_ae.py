"""LSTM Autoencoder for streaming IIoT anomaly detection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.base import AnomalyDetector
from pipeline.config import DEEP_HIDDEN_DIM, DEEP_N_LAYERS


class LSTMAEModel(nn.Module):
    """Inner PyTorch nn.Module implementing the LSTM autoencoder."""

    def __init__(self, n_features: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Encoder: maps (batch, 1, n_features) → hidden state
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )

        # Decoder: maps repeated hidden vector → (batch, 1, n_features)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=n_features,
            num_layers=1,
            batch_first=True,
        )

        # Final linear projection
        self.reconstruction = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, n_features)

        Returns:
            recon: (batch, 1, n_features)
        """
        # Encode: last hidden state from final encoder layer
        _, (h_n, _) = self.encoder(x)          # h_n: (n_layers, batch, hidden_dim)
        last_hidden = h_n[-1]                   # (batch, hidden_dim)

        # Decode: use last hidden vector as input repeated over seq_len=1
        dec_input = last_hidden.unsqueeze(1)    # (batch, 1, hidden_dim)
        dec_out, _ = self.decoder(dec_input)    # (batch, 1, n_features)

        recon = self.reconstruction(dec_out)    # (batch, 1, n_features)
        return recon


class LSTMAutoencoder(AnomalyDetector):
    """
    LSTM Autoencoder anomaly detector for windowed IIoT feature vectors.

    Input windows are treated as single-step sequences:
        (batch, n_features)  →  (batch, 1, n_features)

    This is correct for pre-aggregated statistical feature vectors where the
    temporal structure within a window is already collapsed into statistics.
    """

    name: str = "LSTM_AE"

    def __init__(
        self,
        hidden_dim: int = DEEP_HIDDEN_DIM,
        n_layers: int = DEEP_N_LAYERS,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self._model: LSTMAEModel | None = None
        self._device: torch.device | None = None

    # ── Model construction ────────────────────────────────────────────────

    def _build_model(self, n_features: int) -> None:
        """Instantiate the inner nn.Module and move it to the target device."""
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = LSTMAEModel(
            n_features=n_features,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
        ).to(self._device)

    # ── Core interface ────────────────────────────────────────────────────

    def fit(self, X_normal: np.ndarray) -> "LSTMAutoencoder":
        """
        Fit the autoencoder on normal (non-anomalous) windows.

        Args:
            X_normal: (n_samples, n_features) float32-compatible array of normal data.

        Returns:
            self
        """
        X_normal = np.asarray(X_normal, dtype=np.float32)
        if X_normal.ndim == 1:
            X_normal = X_normal.reshape(1, -1)

        n_samples, n_features = X_normal.shape
        self._build_model(n_features)
        self.n_features_in_ = n_features

        # Convert to (n_samples, 1, n_features) tensor
        X_tensor = torch.from_numpy(X_normal).unsqueeze(1).to(self._device)

        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=64,
            shuffle=True,
            drop_last=False,
        )

        optimizer = torch.optim.Adam(self._model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        best_loss: float = float("inf")
        patience_counter: int = 0
        best_state: dict = {}

        self._model.train()
        for epoch in range(50):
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
                best_state = {
                    k: v.cpu().clone() for k, v in self._model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= 10:
                    break

        # Restore best weights
        if best_state:
            self._model.load_state_dict(
                {k: v.to(self._device) for k, v in best_state.items()}
            )

        self._is_fitted = True

        # Set threshold at 99th percentile of reconstruction errors on training data
        self.set_threshold_percentile(X_normal, 99.0)

        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute per-sample MSE reconstruction error (anomaly score).

        Args:
            X: (n_samples, n_features) array.

        Returns:
            scores: (n_samples,) float32 array; higher = more anomalous.
        """
        self._check_fitted()
        X = self._validate_input(X)

        X_tensor = torch.from_numpy(X).unsqueeze(1).to(self._device)  # (n, 1, n_features)

        self._model.eval()
        with torch.no_grad():
            recon = self._model(X_tensor)  # (n, 1, n_features)

        # MSE per sample: mean over seq_len=1 and n_features
        diff = (X_tensor - recon) ** 2       # (n, 1, n_features)
        scores = diff.mean(dim=(1, 2))       # (n,)
        return scores.cpu().numpy().astype(np.float32)

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """
        Save the detector. The inner nn.Module weights are stored with torch.save;
        the outer detector attributes are stored with pickle via the base class
        mechanism, but with _model set to None to avoid double-serialisation.

        Two files are written:
          <path>         — pickle of the detector (model weights excluded)
          <path>.pt      — torch state_dict of the inner nn.Module
        """
        import pickle

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save model weights separately
        model_path = path.with_suffix(path.suffix + ".pt")
        if self._model is not None:
            torch.save(self._model.state_dict(), model_path)

        # Pickle the detector without the nn.Module
        model_ref = self._model
        self._model = None
        try:
            with open(path, "wb") as f:
                pickle.dump(self, f)
        finally:
            self._model = model_ref

    @classmethod
    def load(cls, path: str | Path) -> "LSTMAutoencoder":
        """
        Load a previously saved LSTMAutoencoder.

        Expects both <path> (pickle) and <path>.pt (state_dict) to exist.
        """
        import pickle

        path = Path(path)
        model_path = path.with_suffix(path.suffix + ".pt")

        with open(path, "rb") as f:
            detector: LSTMAutoencoder = pickle.load(f)

        if detector.n_features_in_ is not None and model_path.exists():
            detector._build_model(detector.n_features_in_)
            state = torch.load(model_path, map_location=detector._device)
            detector._model.load_state_dict(state)
            detector._model.eval()

        return detector
