"""
Build and save the Ensemble detector from already-trained component models.

The ensemble uses soft voting over min-max normalised anomaly scores from
the five classical detectors (IF, LOF, OCSVM, ZScore, ECOD).  Deep and
online detectors are excluded because SKAB fault patterns (constant sensor
readings during valve closure) produce reconstruction inversion — lower
reconstruction error for anomalies than for normal dynamic operation —
making their anomaly scores negatively correlated with ground truth.

Usage:
    python3 -m training.train_ensemble \
        --dataset skab --window-sec 30

    # Run all window sizes
    python3 -m training.train_ensemble --dataset skab --all
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.config import MODELS_DIR, WINDOW_SIZES
from models.ensemble import EnsembleDetector

logger = logging.getLogger(__name__)

# Detectors included in the classical ensemble.
# Deep models are excluded due to reconstruction inversion on SKAB.
ENSEMBLE_COMPONENTS = ["IF", "LOF", "OCSVM", "ZScore", "ECOD"]


def train_ensemble(dataset_name: str, window_sec: int) -> Path:
    """Build ensemble from saved components, calibrate threshold, save."""
    from data.skab.loader import load_skab_for_training
    from data.metropt.loader import load_metropt_for_training

    loaders = {"skab": load_skab_for_training, "metropt": load_metropt_for_training}
    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid: {list(loaders)}")

    model_path = MODELS_DIR / f"{dataset_name}_Ensemble_W{window_sec}.pkl"

    logger.info(
        "Building Ensemble for %s W%d from components: %s",
        dataset_name, window_sec, ENSEMBLE_COMPONENTS,
    )

    ensemble = EnsembleDetector.from_saved_models(
        model_dir=MODELS_DIR,
        dataset_name=dataset_name,
        window_sec=window_sec,
        detector_names=ENSEMBLE_COMPONENTS,
    )

    _, X_normal_val, _, _ = loaders[dataset_name](window_sec=window_sec)

    # Fit sets threshold_ at 99th percentile of ensemble scores on val data;
    # Track A will recalibrate it to 95th percentile as usual.
    ensemble.fit(X_normal_val)
    ensemble.save(model_path)

    logger.info("Ensemble saved → %s  (threshold=%.6f)", model_path, ensemble.threshold_)
    return model_path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build classical soft-voting ensemble.")
    p.add_argument("--dataset", choices=["skab", "metropt"], default="skab")
    p.add_argument("--window-sec", type=int, default=30, dest="window_sec")
    p.add_argument("--all", action="store_true", help="Build for all window sizes")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()

    windows = WINDOW_SIZES if args.all else [args.window_sec]
    for w in windows:
        try:
            p = train_ensemble(args.dataset, w)
            print(f"OK  {args.dataset} W{w} → {p.name}")
        except Exception as exc:
            logger.error("Failed for %s W%d: %s", args.dataset, w, exc)
            print(f"ERR {args.dataset} W{w}: {exc}")
