"""
Train deep sequence models (LSTM_AE, AnomalyTransformer, TranAD) on RAW sensor
windows (N, W, C) rather than pre-extracted feature vectors.

This is the architecturally correct approach: sequence models process the raw
time-series within each window, allowing temporal pattern learning.

Usage:
    python -m training.train_deep_raw --dataset skab --window-sec 30
    python -m training.train_deep_raw --dataset skab --all
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.config import (
    ALL_DETECTORS,
    DEEP_EPOCHS,
    MODELS_DIR,
    RANDOM_SEED,
    WINDOW_SIZES,
)
from data.skab.loader import load_skab_raw_for_training

logger = logging.getLogger(__name__)

_RAW_DEEP_DETECTORS = ["LSTM_AE", "AnomalyTransformer", "TranAD"]

_DATASET_RAW_LOADERS = {
    "skab": load_skab_raw_for_training,
}


def train_deep_raw(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
) -> None:
    """Train one deep model on raw sensor data and save it."""
    if detector_name not in _RAW_DEEP_DETECTORS:
        raise ValueError(f"{detector_name} is not a deep sequence model")

    loader = _DATASET_RAW_LOADERS.get(dataset_name)
    if loader is None:
        raise ValueError(f"No raw loader for dataset '{dataset_name}'")

    logger.info("[RawDeep] %s / %s / W%d — loading raw windows...", dataset_name, detector_name, window_sec)
    X_train, X_val, X_test, y_test = loader(window_sec=window_sec)

    logger.info(
        "[RawDeep] Train: %s  Val: %s  Test: %s  anomaly_rate: %.1f%%",
        X_train.shape, X_val.shape, X_test.shape, 100.0 * y_test.mean()
    )

    n_samples, W, C = X_train.shape
    logger.info("[RawDeep] Window shape: (%d time steps, %d channels)", W, C)

    # LSTM_AE accepts 3D (N, W, C) natively.
    # AT and TranAD accept 2D (N, D) — flatten raw windows to (N, W*C).
    if detector_name == "LSTM_AE":
        X_fit = X_train
        X_val_fit = X_val
        X_test_score = X_test
    else:
        X_fit = X_train.reshape(n_samples, W * C)
        X_val_fit = X_val.reshape(len(X_val), W * C)
        X_test_score = X_test.reshape(len(X_test), W * C)

    # Build detector
    if detector_name == "LSTM_AE":
        from models.deep.lstm_ae import LSTMAutoencoder
        detector = LSTMAutoencoder(
            hidden_dim=32,
            n_layers=1,
            epochs=30,
            lr=1e-3,
            batch_size=64,
            patience=8,
        )
    elif detector_name == "AnomalyTransformer":
        from models.deep.anomaly_transformer import AnomalyTransformerDetector
        detector = AnomalyTransformerDetector(
            d_model=32,
            n_heads=4,
            n_layers=2,
            epochs=30,
            batch=64,
            patience=8,
        )
    elif detector_name == "TranAD":
        from models.deep.tranad import TranADDetector
        detector = TranADDetector(
            d_model=32,
            n_heads=4,
            n_layers=2,
            epochs=30,
            batch=64,
            patience=8,
        )

    logger.info("[RawDeep] Training %s on %d windows (shape: %s)...",
                detector_name, n_samples, X_fit.shape)
    detector.fit(X_fit)

    # Tag model with input mode so evaluation can use the correct data loader.
    detector.input_mode = "raw"
    detector._raw_W = W
    detector._raw_C = C

    # Evaluate ROC-AUC on test set to report training quality
    scores = detector.score_samples(X_test_score)
    from sklearn.metrics import roc_auc_score
    if y_test.sum() > 0 and y_test.sum() < len(y_test):
        roc = roc_auc_score(y_test, scores)
        logger.info("[RawDeep] Test ROC-AUC (train threshold): %.4f", roc)

    # Save model
    model_path = MODELS_DIR / f"{dataset_name}_{detector_name}_W{window_sec}.pkl"
    detector.save(model_path)
    logger.info("[RawDeep] Saved to %s", model_path)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train deep models on raw sensor windows.")
    parser.add_argument("--dataset", choices=list(_DATASET_RAW_LOADERS), default="skab")
    parser.add_argument(
        "--detector",
        choices=_RAW_DEEP_DETECTORS,
        default="LSTM_AE",
        help="Deep detector to train (default: LSTM_AE).",
    )
    parser.add_argument("--window-sec", type=int, default=30, dest="window_sec")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train all deep detectors at all window sizes.",
    )
    return parser.parse_args(argv)


def _run_all() -> None:
    for dataset_name in _DATASET_RAW_LOADERS:
        for detector_name in _RAW_DEEP_DETECTORS:
            for window_sec in WINDOW_SIZES:
                try:
                    train_deep_raw(dataset_name, detector_name, window_sec)
                except Exception as exc:
                    logger.error(
                        "Error: %s / %s / W%d — %s",
                        dataset_name, detector_name, window_sec, exc,
                        exc_info=True,
                    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()
    if args.all:
        _run_all()
    else:
        train_deep_raw(args.dataset, args.detector, args.window_sec)
