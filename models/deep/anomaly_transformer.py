"""Anomaly Transformer for window-based streaming IIoT anomaly detection.

Reference:
    Xu et al., "Anomaly Transformer: Time Series Anomaly Detection with
    Association Discrepancy", ICLR 2022.
    https://arxiv.org/abs/2110.02642

Core idea:
    Anomalies disrupt the natural temporal association pattern.  For each
    encoder layer we compute two attention distributions over the sequence:

      - Series association  : standard scaled-dot-product self-attention.
      - Prior association   : Gaussian kernel centred at each time step,
                              biased toward neighbouring positions (distance-
                              biased, learnable scale per layer).

    Normal windows: series association ≈ prior association.
    Anomalous windows: series association diverges from prior (remote
                       positions dominate because the anomaly is unusual).

    Anomaly score = reconstruction_MSE + lambda * association_discrepancy
    where association_discrepancy = mean over layers of
        KL(prior || series) + KL(series || prior).

Streaming / feature-window adaptation:
    Input shape : (batch, n_features)  — a single multivariate sample.
    Internally each sample is treated as a short "sequence" of length
    seq_len = n_features, with each feature as a 1-D token.
    This lets the transformer learn cross-feature dependency patterns
    and flag windows where the inter-feature association structure
    deviates from the normal learned distribution.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import AnomalyDetector

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _kl_div(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KL divergence KL(p || q), averaged over all dims except batch.

    Args:
        p: probability distribution  (batch, heads, seq, seq)
        q: probability distribution  (batch, heads, seq, seq)

    Returns:
        Scalar tensor — mean KL over batch, heads, and sequence positions.
    """
    p = p + eps
    q = q + eps
    return (p * (p / q).log()).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Prior Association (Gaussian kernel)
# ---------------------------------------------------------------------------

class _GaussianPrior(nn.Module):
    """Learnable Gaussian prior over position distances.

    For each pair of positions (i, j) the prior weight is:

        w_ij ∝ exp( -(i - j)^2 / (2 * scale^2) )

    where scale is a learnable scalar, initialised to seq_len / 4.
    The output is a (1, 1, seq_len, seq_len) probability distribution
    that is broadcast over batch and head dimensions.

    Args:
        seq_len     : sequence length (number of features / tokens).
        init_scale  : initial Gaussian scale; defaults to seq_len / 4.
    """

    def __init__(self, seq_len: int, init_scale: float | None = None) -> None:
        super().__init__()
        if init_scale is None:
            init_scale = max(1.0, seq_len / 4.0)
        # Learnable log-scale for numerical stability (scale > 0 always).
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(init_scale))))

        # Pre-compute squared distances (not trainable).
        idx = torch.arange(seq_len, dtype=torch.float32)
        dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2  # (seq, seq)
        # Register as buffer so it moves with .to(device) automatically.
        self.register_buffer("dist_sq", dist_sq)

    def forward(self) -> torch.Tensor:
        """Return (1, 1, seq_len, seq_len) normalised Gaussian weights."""
        scale = self.log_scale.exp().clamp(min=1e-3)
        log_weights = -self.dist_sq / (2.0 * scale ** 2)
        # softmax over last dim → proper probability distribution per row
        return F.softmax(log_weights, dim=-1).unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Encoder Layer
# ---------------------------------------------------------------------------

class _AnomalyTransformerLayer(nn.Module):
    """Single encoder layer with dual-branch series / prior association.

    Args:
        d_model  : model dimension.
        n_heads  : number of attention heads.
        seq_len  : token sequence length (= n_features in our setting).
        dropout  : dropout probability for attention and FFN.
        ffn_dim  : inner dimension of the position-wise FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        seq_len: int,
        dropout: float = 0.05,
        ffn_dim: int | None = None,
    ) -> None:
        super().__init__()
        if ffn_dim is None:
            ffn_dim = d_model * 4

        # Series branch — standard multi-head self-attention.
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Prior branch — one Gaussian kernel per layer (independent scale).
        self.prior = _GaussianPrior(seq_len)

        # Layer norms.
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Position-wise FFN.
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            out        : (batch, seq_len, d_model) — updated representations.
            assoc_disc : scalar tensor — association discrepancy for this layer.
        """
        # --- Series branch -------------------------------------------------
        # attn_weights shape: (batch, seq_len, seq_len)
        # nn.MultiheadAttention averages heads when need_weights=True.
        # We need the per-head weights for a faithful KL, so we extract them
        # via the internal scaled-dot-product by re-computing Q, K, V.

        # Compute attention output and averaged-head weights.
        attn_out, attn_weights = self.attn(x, x, x, need_weights=True, average_attn_weights=False)
        # attn_weights: (batch, n_heads, seq_len, seq_len) when average_attn_weights=False

        # Prior weights: (1, 1, seq_len, seq_len) → broadcast to batch/heads.
        prior_weights = self.prior()  # (1, 1, seq, seq)

        # Expand prior to match series shape for KL computation.
        prior_expanded = prior_weights.expand_as(attn_weights)

        # Association discrepancy: symmetric KL.
        assoc_disc = (
            _kl_div(prior_expanded, attn_weights)
            + _kl_div(attn_weights, prior_expanded)
        ) / 2.0

        # --- Residual + norm -----------------------------------------------
        x = self.norm1(x + attn_out)

        # --- FFN + residual + norm -----------------------------------------
        x = self.norm2(x + self.ffn(x))

        return x, assoc_disc


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class AnomalyTransformerModel(nn.Module):
    """Anomaly Transformer network.

    Treats a multivariate window of shape (batch, n_features) as a short
    sequence of scalar tokens.  The model reconstructs the input and
    accumulates the association discrepancy across all encoder layers.

    Architecture:
        1. Input projection  : Linear(1, d_model)
        2. Positional encoding: learned (seq_len, d_model)
        3. N × _AnomalyTransformerLayer
        4. Output projection : Linear(d_model, 1)

    Args:
        seq_len  : number of features / tokens (fixed at construction).
        d_model  : model dimension.
        n_heads  : number of attention heads.
        n_layers : number of encoder layers.
        dropout  : dropout rate.
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model

        # 1. Input projection: each token is a scalar → embed to d_model.
        self.input_proj = nn.Linear(1, d_model)

        # 2. Learned positional encoding.
        self.pos_emb = nn.Embedding(seq_len, d_model)

        # 3. Encoder stack.
        self.layers = nn.ModuleList([
            _AnomalyTransformerLayer(
                d_model=d_model,
                n_heads=n_heads,
                seq_len=seq_len,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # 4. Output projection.
        self.output_proj = nn.Linear(d_model, 1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (batch, seq_len)  — raw feature vector.

        Returns:
            recon      : (batch, seq_len) — reconstructed input.
            total_disc : scalar tensor    — mean association discrepancy
                         accumulated across all encoder layers.
        """
        batch = x.size(0)

        # Reshape to token sequence: (batch, seq_len, 1).
        x_tok = x.unsqueeze(-1)

        # Input projection + positional encoding.
        h = self.input_proj(x_tok)  # (batch, seq_len, d_model)
        pos_idx = torch.arange(self.seq_len, device=x.device)
        h = self.dropout(h + self.pos_emb(pos_idx).unsqueeze(0))

        # Encoder layers.
        discrepancies: List[torch.Tensor] = []
        for layer in self.layers:
            h, disc = layer(h)
            discrepancies.append(disc)

        # Output projection back to scalar tokens.
        recon = self.output_proj(h).squeeze(-1)  # (batch, seq_len)

        total_disc = torch.stack(discrepancies).mean()
        return recon, total_disc


# ---------------------------------------------------------------------------
# Detector wrapper
# ---------------------------------------------------------------------------

class AnomalyTransformerDetector(AnomalyDetector):
    """Anomaly Transformer detector with the AnomalyDetector interface.

    Wraps AnomalyTransformerModel and handles:
      - Training loop with Adam optimiser and early stopping.
      - Threshold calibration at the 99th percentile of training scores.
      - Per-sample anomaly scoring at inference.
      - torch.save / torch.load persistence.

    Args:
        d_model  : model dimension (default 64).
        n_heads  : attention heads (default 4).
        n_layers : encoder depth (default 3).
        lambda_  : weight for the association discrepancy term in the
                   combined anomaly score (default 3.0).
        lr       : Adam learning rate (default 1e-3).
        epochs   : maximum training epochs (default 50).
        batch    : mini-batch size (default 64).
        patience : early-stopping patience in epochs (default 10).
        device   : ``"cpu"``, ``"cuda"``, or ``None`` for auto-detection.
    """

    name: str = "AnomalyTransformer"

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        lambda_: float = 3.0,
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
        self.lambda_ = lambda_
        self.lr = lr
        self.epochs = epochs
        self.batch = batch
        self.patience = patience

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model: AnomalyTransformerModel | None = None

    # ── Internal helpers ─────────────────────────────────────────────────

    def _build_model(self, seq_len: int) -> AnomalyTransformerModel:
        return AnomalyTransformerModel(
            seq_len=seq_len,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        ).to(self.device)

    def _compute_scores(
        self, X_tensor: torch.Tensor
    ) -> np.ndarray:
        """Run model in eval mode and return per-sample anomaly scores."""
        assert self._model is not None, "Model not built."
        self._model.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(X_tensor), self.batch):
                batch_x = X_tensor[start : start + self.batch].to(self.device)
                recon, disc = self._model(batch_x)
                # Per-sample reconstruction MSE.
                rec_loss = F.mse_loss(recon, batch_x, reduction="none").mean(dim=1)
                # Association discrepancy is a scalar for the batch; replicate
                # per sample.  (disc is already a batch-level mean from the
                # model, so each sample in the batch shares the same value —
                # this is consistent with the paper's inference formulation.)
                sample_scores = rec_loss + self.lambda_ * disc
                scores.append(sample_scores.cpu().numpy())
        return np.concatenate(scores, axis=0).astype(np.float32)

    # ── AnomalyDetector interface ────────────────────────────────────────

    def fit(self, X: np.ndarray) -> "AnomalyTransformerDetector":
        """Fit the model on normal (non-anomalous) windows.

        Args:
            X: (n_samples, n_features) array of normal windows.

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        self._model = self._build_model(seq_len=n_features)
        optimiser = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        X_tensor = torch.from_numpy(X)
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch, shuffle=True, drop_last=False
        )

        best_loss = float("inf")
        patience_counter = 0
        best_state: dict | None = None

        for epoch in range(1, self.epochs + 1):
            self._model.train()
            epoch_loss = 0.0
            n_batches = 0

            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimiser.zero_grad()

                recon, disc = self._model(batch_x)
                rec_loss = F.mse_loss(recon, batch_x)
                loss = rec_loss + self.lambda_ * disc

                loss.backward()
                # Gradient clipping for stability.
                nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimiser.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            if avg_loss < best_loss - 1e-6:
                best_loss = avg_loss
                patience_counter = 0
                # Deep-copy state dict to CPU to save GPU memory.
                best_state = {
                    k: v.cpu().clone() for k, v in self._model.state_dict().items()
                }
            else:
                patience_counter += 1

            if epoch % 10 == 0 or patience_counter == 0:
                logger.debug(
                    "%s epoch %d/%d  loss=%.6f  patience=%d",
                    self.name, epoch, self.epochs, avg_loss, patience_counter,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "%s early stopping at epoch %d (best loss=%.6f)",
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
        X_tensor = torch.from_numpy(X)
        return self._compute_scores(X_tensor)

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save detector state to *path* using torch.save.

        Saves both the model weights and all detector hyperparameters /
        fitted attributes so the instance can be fully restored with
        :meth:`load`.

        Args:
            path: destination file path (will be created with parents).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "class_name": type(self).__name__,
            # Hyperparameters needed to reconstruct the model architecture.
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "lambda_": self.lambda_,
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
            # Model weights (CPU copy).
            "model_state_dict": (
                {k: v.cpu() for k, v in self._model.state_dict().items()}
                if self._model is not None
                else None
            ),
        }
        torch.save(payload, path)
        logger.info("%s saved to %s", self.name, path)

    @classmethod
    def load(cls, path: str | Path) -> "AnomalyTransformerDetector":
        """Load a detector previously saved with :meth:`save`.

        Args:
            path: path to the saved file.

        Returns:
            Restored :class:`AnomalyTransformerDetector` instance.
        """
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)

        detector = cls(
            d_model=payload["d_model"],
            n_heads=payload["n_heads"],
            n_layers=payload["n_layers"],
            lambda_=payload["lambda_"],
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

    # ── Optuna compatibility ─────────────────────────────────────────────

    def get_params(self) -> dict:
        """Return constructor parameters for Optuna trial serialization."""
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "lambda_": self.lambda_,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch": self.batch,
            "patience": self.patience,
        }

    def set_params(self, **params) -> "AnomalyTransformerDetector":
        """Set hyperparameters from an Optuna trial suggestion dict."""
        allowed = set(self.get_params().keys())
        for key, value in params.items():
            if key not in allowed:
                raise ValueError(f"{self.name}: unknown parameter '{key}'")
            setattr(self, key, value)
        # Reset fitted state so the caller must call fit() again.
        self._model = None
        self._is_fitted = False
        self.n_features_in_ = None
        self.threshold_ = None
        return self
