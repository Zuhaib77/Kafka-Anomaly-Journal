"""
Train classical/online detectors on synthetic 8-channel IIoT data.

Produces `synthetic_{detector}_W{window_sec}.pkl` in MODELS_DIR.  These models
are the zero-shot baseline (Track B): trained on no real data, evaluated
on real SKAB and MetroPT windows (Track B/C evaluate SKAB; MetroPT requires
a 15-channel synthetic variant — handled by --n-channels override).

Usage:
    # All classical detectors × all window sizes (default 8 channels → SKAB)
    python3 -m training.train_synthetic --all

    # Single run
    python3 -m training.train_synthetic --detector IF --window-sec 30

    # 15-channel variant for MetroPT Track B/C
    python3 -m training.train_synthetic --all --n-channels 15 --prefix synthetic_metropt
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

from pipeline.config import CLASSICAL_DETECTORS, MODELS_DIR, RANDOM_SEED, WINDOW_SIZES
from data.synthetic.generator import generate_windowed

logger = logging.getLogger(__name__)

# Detectors supported for synthetic pre-training (classical only —
# online/deep are excluded; HST/RRCF are streaming-fit and won't generalise
# zero-shot on different feature distributions)
SYNTHETIC_DETECTORS = CLASSICAL_DETECTORS  # ["IF", "LOF", "OCSVM", "ZScore", "ECOD"]

_DETECTOR_REGISTRY = {
    "IF":    ("models.classical.isolation_forest", "IsolationForestDetector"),
    "LOF":   ("models.classical.lof",              "LOFDetector"),
    "OCSVM": ("models.classical.ocsvm",            "OCSVMAnomalyDetector"),
    "ZScore": ("models.classical.zscore",          "ZScoreAnomalyDetector"),
    "ECOD":  ("models.classical.ecod",             "ECOD"),
}


def _load_detector_cls(name: str):
    module_path, class_name = _DETECTOR_REGISTRY[name]
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def train_synthetic(
    detector_name: str,
    window_sec: int,
    n_channels: int = 8,
    n_windows: int = 5_000,
    prefix: str = "synthetic",
    seed: int = RANDOM_SEED,
) -> Path:
    """Generate synthetic windowed data, fit detector, save to MODELS_DIR."""

    model_path = MODELS_DIR / f"{prefix}_{detector_name}_W{window_sec}.pkl"

    logger.info(
        "Synthetic pre-training: %s W%d (%d ch, %d windows, seed=%d)",
        detector_name, window_sec, n_channels, n_windows, seed,
    )

    # Generate 80/20 normal split for fit/threshold-calibration
    X_normal_all, X_test, y_test = generate_windowed(
        n_channels=n_channels,
        window_rows=window_sec,       # 1 Hz → rows == seconds
        n_windows=n_windows,
        anomaly_rate=0.35,
        seed=seed,
    )
    n_train = int(len(X_normal_all) * 0.80)
    X_train = X_normal_all[:n_train]
    X_val   = X_normal_all[n_train:]

    logger.info(
        "  X_train: %s  X_val: %s  X_test: %s  anom=%.1f%%",
        X_train.shape, X_val.shape, X_test.shape, 100 * y_test.mean(),
    )

    DetCls = _load_detector_cls(detector_name)
    detector = DetCls()
    detector.fit(X_train)
    detector.set_threshold_percentile(X_val, percentile=95.0)

    detector.save(model_path)
    logger.info("  Saved → %s  (threshold=%.6f)", model_path, detector.threshold_)
    return model_path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train classical detectors on synthetic IIoT data."
    )
    p.add_argument(
        "--detector",
        choices=SYNTHETIC_DETECTORS,
        default="IF",
    )
    p.add_argument("--window-sec", type=int, default=30, dest="window_sec")
    p.add_argument("--n-channels", type=int, default=8, dest="n_channels",
                   help="Sensor channels (8=SKAB, 15=MetroPT)")
    p.add_argument("--n-windows",  type=int, default=5000, dest="n_windows")
    p.add_argument("--prefix",     type=str, default="synthetic",
                   help="Model filename prefix (default: 'synthetic')")
    p.add_argument("--all", action="store_true",
                   help="Train all classical detectors × all window sizes")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()

    combos = (
        [(d, w) for d in SYNTHETIC_DETECTORS for w in WINDOW_SIZES]
        if args.all
        else [(args.detector, args.window_sec)]
    )

    for det, w in combos:
        try:
            p = train_synthetic(
                det, w,
                n_channels=args.n_channels,
                n_windows=args.n_windows,
                prefix=args.prefix,
            )
            print(f"OK  {det} W{w} → {p.name}")
        except Exception as exc:
            logger.error("Failed %s W%d: %s", det, w, exc)
            print(f"ERR {det} W{w}: {exc}")
