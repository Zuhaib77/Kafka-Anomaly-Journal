"""TranAD for window-based streaming IIoT anomaly detection.

Reference:
    Tuli et al., "TranAD: Deep Transformer Networks for Anomaly Detection
    in Multivariate Time Series Data", VLDB 2022.
    https://arxiv.org/abs/2201.07284

Core concept:
    Two-phase adversarial training with a shared transformer encoder and
    two independent decoder heads (W1, W2).

    Phase 1 — standard reconstruction:
        z       = encoder(x)
        x1_hat  = decoder_1(z)

    Phase 2 — adversarial amplification:
        x2_hat  = decoder_2(z + (x - x1_hat))   # W2 sees W1's residual

    Training loss with epoch-dependent weighting:
        L = (1/epoch) * MSE(x, x1_hat)
          + (1 - 1/epoch) * MSE(x, x2_hat)

    As training progresses the weight shifts from W1 toward W2, forcing W2
    to specialise on the hard cases that W1 struggles with.  This adversarial
    pressure sharpens the score boundary between normal and anomalous windows.

    Inference score (per sample):
        s = 0.5 * MSE(x, x1_hat) + 0.5 * MSE(x, x2_hat)

Feature-window adaptation:
    Input shape : (batch, n_features)
    Internally reshaped to (batch, seq_len=n_features, 1) so each feature
    becomes a 1-D token.  The transformer learns cross-feature dependency
    patterns within each window rather than temporal patterns across windows.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import AnomalyDetector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inner nn.Module
# ---------------------------------------------------------------------------

class TranADModel(nn.Module):
    """TranAD inner network.

    Architecture:
        1. Input projection   : Linear(1, d_model)  — scalar token → embedding
        2. Positional encoding: learned Embedding(seq_len, d_model)
        3. Encoder            : TransformerEncoder with n_layers
        4. Decoder 1 (W1)     : TransformerDecoder + Linear(d_model, 1)
        5. Decoder 2 (W2)     : TransformerDecoder + Linear(d_model, 1)

    Args:
        seq_len  : number of tokens == n_features.
        d_model  : embedding / model dimension.
        n_heads  : number of attention heads in each sub-layer.
        n_layers : number of encoder / decoder layers (shared depth).
        dropout  : dropout probability in attention and FFN sub-layers.
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model

        # 1. Scalar token → d_model embedding.
        self.input_proj = nn.Linear(1, d_model)

        # 2. Learned positional encoding.
        self.pos_emb = nn.Embedding(seq_len, d_model)

        # 3. Shared encoder.
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # 4. Decoder W1 — standard reconstruction.
        dec_layer_1 = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder_1 = nn.TransformerDecoder(dec_layer_1, num_layers=n_layers)
        self.out_proj_1 = nn.Linear(d_model, 1)

        # 5. Decoder W2 — adversarial residual decoder.
        dec_layer_2 = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder_2 = nn.TransformerDecoder(dec_layer_2, num_layers=n_layers)
        self.out_proj_2 = nn.Linear(d_model, 1)

        # Dropout applied after embedding + positional encoding.
        self.dropout = nn.Dropout(dropout)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """Project raw token sequence to d_model space with positional encoding.

        Args:
            x: (batch, seq_len, 1) raw scalar tokens.

        Returns:
            (batch, seq_len, d_model) embedded representation.
        """
        h = self.input_proj(x)                                   # (B, S, d_model)
        pos_idx = torch.arange(self.seq_len, device=x.device)
        h = self.dropout(h + self.pos_emb(pos_idx).unsqueeze(0)) # (B, S, d_model)
        return h

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Two-phase adversarial forward pass.

        Args:
            x: (batch, seq_len, 1) — tokenised feature window.

        Returns:
            x1_hat : (batch, seq_len, 1) — W1 reconstruction.
            x2_hat : (batch, seq_len, 1) — W2 adversarial reconstruction.
        """
        h = self._embed(x)                     # (B, S, d_model)

        # Encoder produces memory for both decoders.
        z = self.encoder(h)                    # (B, S, d_model)

        # Phase 1: W1 reconstructs from encoder memory alone.
        d1 = self.decoder_1(h, z)              # (B, S, d_model)  tgt=h, mem=z
        x1_hat = self.out_proj_1(d1)           # (B, S, 1)

        # Phase 2: W2 query is augmented with W1's residual.
        # Residual in embedding space: project (x - x1_hat) to d_model and add.
        residual_tok = x - x1_hat              # (B, S, 1)
        residual_emb = self.input_proj(residual_tok)  # (B, S, d_model)
        h2 = z + residual_emb                  # (B, S, d_model)

        d2 = self.decoder_2(h2, z)             # (B, S, d_model)
        x2_hat = self.out_proj_2(d2)           # (B, S, 1)

        return x1_hat, x2_hat


# ---------------------------------------------------------------------------
# Detector wrapper
# ---------------------------------------------------------------------------

class TranADDetector(AnomalyDetector):
    """TranAD anomaly detector conforming to the AnomalyDetector interface.

    Wraps TranADModel and handles:
      - Epoch-weighted two-phase adversarial training loop.
      - Adam optimiser with gradient clipping and early stopping.
      - Threshold calibration at the 99th percentile of training scores.
      - Per-sample anomaly scoring at inference.
      - torch.save / torch.load persistence (no pickle for model weights).

    Args:
        d_model  : model / embedding dimension (default 64).
        n_heads  : attention heads in each sub-layer (default 4).
        n_layers : encoder and decoder depth (default 2).
        lr       : Adam learning rate (default 1e-3).
        epochs   : maximum training epochs (default 50).
        batch    : mini-batch size (default 64).
        patience : early-stopping patience in epochs (default 10).
        device   : ``"cpu"``, ``"cuda"``, or ``None`` for auto-detection.
    """

    name: str = "TranAD"

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        lr: float = 1e-3,
        epochs: int = 50,
        batch: int = 64,
        patience: int = 10,
        device: str | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.lr = lr
        self.epochs = epochs
        self.batch = batch
        self.patience = patience

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model: TranADModel | None = None

    # ── Model construction ────────────────────────────────────────────────

    def _build_model(self, seq_len: int) -> TranADModel:
        """Instantiate TranADModel and move it to the target device.

        Args:
            seq_len: number of features / tokens.

        Returns:
            Initialised TranADModel on self.device.
        """
        return TranADModel(
            seq_len=seq_len,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        ).to(self.device)

    # ── Inference helpers ─────────────────────────────────────────────────

    def _compute_scores(self, X_tensor: torch.Tensor) -> np.ndarray:
        """Run the model in eval mode and return per-sample anomaly scores.

        Score = 0.5 * MSE(x, x1_hat) + 0.5 * MSE(x, x2_hat),
        averaged over the token / feature dimension per sample.

        Args:
            X_tensor: (n_samples, seq_len, 1) float tensor on CPU.

        Returns:
            (n_samples,) float32 numpy array; higher means more anomalous.
        """
        assert self._model is not None, "Model not built; call fit() first."
        self._model.eval()
        all_scores: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(X_tensor), self.batch):
                batch_x = X_tensor[start : start + self.batch].to(self.device)

                x1_hat, x2_hat = self._model(batch_x)

                # MSE per sample: mean over seq_len and channel dims.
                err1 = F.mse_loss(x1_hat, batch_x, reduction="none").mean(dim=(1, 2))
                err2 = F.mse_loss(x2_hat, batch_x, reduction="none").mean(dim=(1, 2))
                scores = 0.5 * err1 + 0.5 * err2   # (batch,)

                all_scores.append(scores.cpu().numpy())

        return np.concatenate(all_scores, axis=0).astype(np.float32)

    # ── AnomalyDetector interface ─────────────────────────────────────────

    def fit(self, X: np.ndarray) -> "TranADDetector":
        """Fit TranAD on normal (non-anomalous) windows.

        The training loss uses epoch-dependent weighting that starts by
        training W1 (1/1 = 1.0 on W1) and gradually shifts focus to W2
        (weight on W1 falls as 1/epoch while weight on W2 rises to nearly
        1.0 by the final epoch).

        Args:
            X: (n_samples, n_features) array of normal windows.

        Returns:
            self (fitted).
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        self._model = self._build_model(seq_len=n_features)
        optimiser = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        # Shape expected by TranADModel: (n_samples, seq_len, 1).
        X_tensor = torch.from_numpy(X).unsqueeze(-1)   # (N, S, 1)

        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch,
            shuffle=True,
            drop_last=False,
        )

        best_loss: float = float("inf")
        patience_counter: int = 0
        best_state: dict | None = None

        for epoch in range(1, self.epochs + 1):
            self._model.train()
            epoch_loss = 0.0
            n_batches = 0

            # Epoch weight: w1 = 1/epoch, w2 = 1 - 1/epoch.
            w1 = 1.0 / epoch
            w2 = 1.0 - w1

            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimiser.zero_grad()

                x1_hat, x2_hat = self._model(batch_x)

                loss1 = F.mse_loss(x1_hat, batch_x)
                loss2 = F.mse_loss(x2_hat, batch_x)
                loss = w1 * loss1 + w2 * loss2

                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimiser.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            if avg_loss < best_loss - 1e-6:
                best_loss = avg_loss
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone() for k, v in self._model.state_dict().items()
                }
            else:
                patience_counter += 1

            if epoch % 10 == 0 or patience_counter == 0:
                logger.debug(
                    "%s epoch %d/%d  loss=%.6f  w1=%.4f  w2=%.4f  patience=%d",
                    self.name, epoch, self.epochs, avg_loss, w1, w2, patience_counter,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "%s early stopping at epoch %d (best_loss=%.6f)",
                    self.name, epoch, best_loss,
                )
                break

        # Restore best weights.
        if best_state is not None:
            self._model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )

        self._is_fitted = True

        # Calibrate threshold at 99th percentile of training scores.
        train_scores = self._compute_scores(X_tensor)
        self.threshold_ = float(np.percentile(train_scores, 99.0))

        logger.info(
            "%s fitted on %d samples, n_features=%d, threshold=%.6f",
            self.name, n_samples, n_features, self.threshold_,
        )
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return per-sample anomaly scores (higher = more anomalous).

        Args:
            X: (n_samples, n_features) array.

        Returns:
            scores: (n_samples,) float32 array.
        """
        self._check_fitted()
        X = self._validate_input(X)
        X_tensor = torch.from_numpy(X).unsqueeze(-1)   # (N, S, 1)
        return self._compute_scores(X_tensor)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save the full detector state via torch.save.

        Stores hyperparameters, fitted attributes, and model weights in a
        single file so :meth:`load` can fully restore the instance.

        Args:
            path: destination file path (parent directories are created).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "class_name": type(self).__name__,
            # Hyperparameters (needed to rebuild the model architecture).
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch": self.batch,
            "patience": self.patience,
            "device": self.device,
            # Fitted state.
            "n_features_in_": self.n_features_in_,
            "threshold_": self.threshold_,
            "_is_fitted": self._is_fitted,
            # Input mode metadata (raw vs feature).
            "input_mode": getattr(self, "input_mode", "feature"),
            "_raw_W": getattr(self, "_raw_W", None),
            "_raw_C": getattr(self, "_raw_C", None),
            # Model weights stored on CPU to keep the file device-agnostic.
            "model_state_dict": (
                {k: v.cpu() for k, v in self._model.state_dict().items()}
                if self._model is not None
                else None
            ),
        }
        torch.save(payload, path)
        logger.info("%s saved to %s", self.name, path)

    @classmethod
    def load(cls, path: str | Path) -> "TranADDetector":
        """Load a detector previously saved with :meth:`save`.

        Args:
            path: path to the saved file.

        Returns:
            Fully restored :class:`TranADDetector` instance.
        """
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)

        detector = cls(
            d_model=payload["d_model"],
            n_heads=payload["n_heads"],
            n_layers=payload["n_layers"],
            lr=payload["lr"],
            epochs=payload["epochs"],
            batch=payload["batch"],
            patience=payload["patience"],
            device=payload["device"],
        )
        detector.n_features_in_ = payload["n_features_in_"]
        detector.threshold_ = payload["threshold_"]
        detector._is_fitted = payload["_is_fitted"]
        detector.input_mode = payload.get("input_mode", "feature")
        if payload.get("_raw_W") is not None:
            detector._raw_W = payload["_raw_W"]
        if payload.get("_raw_C") is not None:
            detector._raw_C = payload["_raw_C"]

        if payload["model_state_dict"] is not None and detector.n_features_in_ is not None:
            detector._model = detector._build_model(seq_len=detector.n_features_in_)
            detector._model.load_state_dict(
                {k: v.to(detector.device) for k, v in payload["model_state_dict"].items()}
            )
            detector._model.eval()

        logger.info("%s loaded from %s", cls.name, path)
        return detector

    # ── Optuna compatibility ──────────────────────────────────────────────

    def get_params(self) -> dict:
        """Return constructor parameters for Optuna trial serialisation."""
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch": self.batch,
            "patience": self.patience,
        }

    def set_params(self, **params) -> "TranADDetector":
        """Set hyperparameters from an Optuna trial suggestion dict.

        Resets fitted state so the caller must invoke :meth:`fit` again.
        """
        allowed = set(self.get_params().keys())
        for key, value in params.items():
            if key not in allowed:
                raise ValueError(f"{self.name}: unknown parameter '{key}'")
            setattr(self, key, value)
        self._model = None
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        return self
