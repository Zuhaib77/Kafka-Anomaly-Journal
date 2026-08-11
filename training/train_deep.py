# =============================================================================
# FILE: training/train_deep.py
# Training script for deep learning anomaly detectors.
#
# Supported detectors: LSTM_AE, AnomalyTransformer, TranAD
#
# Usage:
#   python training/train_deep.py --dataset skab --detector LSTM_AE --window-sec 30
#   python training/train_deep.py --dataset pump --detector AnomalyTransformer --window-sec 60
#   python training/train_deep.py --dataset skab --detector TranAD --window-sec 30
#
# Outputs:
#   results/models/{dataset}_{detector}_W{window}.pkl   — saved detector
#   results/tables/deep_train_results.csv               — appended results row
# =============================================================================
from __future__ import annotations

import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# ---------------------------------------------------------------------------
# Project root on sys.path so imports work when invoked as a script.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import (
    ALL_DETECTORS,
    DEFAULT_WINDOW_SEC,
    DEEP_DETECTORS,
    MODELS_DIR,
    TABLES_DIR,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("train_deep")

# ---------------------------------------------------------------------------
# Detector registry
# ---------------------------------------------------------------------------
_DETECTOR_REGISTRY: dict[str, tuple[str, str]] = {
    "LSTM_AE": (
        "models.deep.lstm_ae",
        "LSTMAutoencoder",
    ),
    "AnomalyTransformer": (
        "models.deep.anomaly_transformer",
        "AnomalyTransformerDetector",
    ),
    "TranAD": (
        "models.deep.tranad",
        "TranADDetector",
    ),
}


def _load_detector_class(detector_name: str):
    """Dynamically import and return the detector class by short name."""
    if detector_name not in _DETECTOR_REGISTRY:
        raise ValueError(
            f"Unknown detector '{detector_name}'. "
            f"Choose from: {list(_DETECTOR_REGISTRY)}"
        )
    import importlib

    module_path, class_name = _DETECTOR_REGISTRY[detector_name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_dataset(
    dataset_name: str,
    window_sec: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load windowed feature data for the requested dataset.

    Returns
    -------
    X_normal_train : (n_train, n_features)  — normal windows for fit()
    X_normal_val   : (n_val,   n_features)  — normal windows for FPR check
    X_test         : (n_test,  n_features)  — mixed test windows
    y_test         : (n_test,)              — binary ground-truth labels
    """
    if dataset_name == "skab":
        from data.skab.loader import load_skab_for_training  # type: ignore[import]
        return load_skab_for_training(window_sec=window_sec)
    elif dataset_name == "pump":
        from data.pump_sensor.loader import load_pump_for_training  # type: ignore[import]
        return load_pump_for_training(window_sec=window_sec)
    elif dataset_name == "metropt":
        from data.metropt.loader import load_metropt_for_training  # type: ignore[import]
        return load_metropt_for_training(window_sec=window_sec)
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Choose from: skab, pump, metropt"
        )


# ---------------------------------------------------------------------------
# Validation helper: false-positive rate on purely normal windows
# ---------------------------------------------------------------------------

def _compute_fpr(detector, X_normal_val: np.ndarray) -> float:
    """
    Return the false-positive rate (FPR) on normal-only validation data.

    All windows are truly normal, so any window flagged as anomalous is a
    false positive.  FPR = FP / (FP + TN) = FP / N_normal.

    Args:
        detector : fitted AnomalyDetector instance.
        X_normal_val: (n_val, n_features) array of normal windows only.

    Returns:
        fpr: float in [0.0, 1.0]
    """
    y_pred = detector.predict(X_normal_val)
    n_total = len(y_pred)
    if n_total == 0:
        return 0.0
    fpr = float(y_pred.sum()) / n_total
    return fpr


# ---------------------------------------------------------------------------
# Results CSV helper
# ---------------------------------------------------------------------------

_RESULTS_CSV_COLUMNS = [
    "timestamp",
    "dataset",
    "detector",
    "window_sec",
    "n_train",
    "n_val",
    "n_test",
    "val_fpr",
    "fpr_pass",
    "test_f1",
    "test_precision",
    "test_recall",
    "model_path",
]


def _append_results_csv(results_path: Path, row: dict) -> None:
    """
    Append a single row to the deep_train_results.csv file.

    Creates the file with a header row if it does not yet exist.

    Args:
        results_path : absolute path to the CSV file.
        row          : dict whose keys are a superset of _RESULTS_CSV_COLUMNS.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not results_path.exists()

    with open(results_path, "a", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=_RESULTS_CSV_COLUMNS,
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    log.info("Results row appended → %s", results_path)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train_and_save(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
    fpr_threshold: float = 0.05,
) -> Path:
    """
    Full training pipeline for one (dataset, detector, window_sec) combination.

    Steps
    -----
    1. Load data: (X_normal_train, X_normal_val, X_test, y_test).
    2. Instantiate the detector class.
    3. Fit on X_normal_train.
    4. Validate: check that the fitted threshold yields FPR < fpr_threshold on
       X_normal_val; log a warning if it does not (threshold is not re-tuned
       here because deep models calibrate during fit).
    5. Evaluate on X_test: compute window-level F1, precision, recall.
    6. Save the fitted model.
    7. Append a results row to deep_train_results.csv.

    Args:
        dataset_name  : "skab" or "pump".
        detector_name : "LSTM_AE", "AnomalyTransformer", or "TranAD".
        window_sec    : window duration in seconds.
        fpr_threshold : maximum acceptable FPR on validation data (default 0.05).

    Returns:
        Path to the saved model file.
    """
    log.info(
        "=== Deep training: dataset=%s  detector=%s  window=%ds ===",
        dataset_name, detector_name, window_sec,
    )

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    log.info("Loading data …")
    X_normal_train, X_normal_val, X_test, y_test = _load_dataset(
        dataset_name, window_sec
    )

    log.info(
        "Data loaded: train=%d  val=%d  test=%d  n_features=%d",
        len(X_normal_train),
        len(X_normal_val),
        len(X_test),
        X_normal_train.shape[1] if X_normal_train.ndim == 2 else -1,
    )

    if y_test is None:
        raise RuntimeError(
            f"Dataset '{dataset_name}' returned no test labels. "
            "Cannot compute F1 — aborting."
        )

    # ------------------------------------------------------------------
    # 2. Instantiate detector
    # ------------------------------------------------------------------
    detector_cls = _load_detector_class(detector_name)
    detector = detector_cls()
    log.info("Instantiated %s", detector_cls.__name__)

    # ------------------------------------------------------------------
    # 3. Fit on normal training windows
    # ------------------------------------------------------------------
    log.info("Fitting detector on %d normal training windows …", len(X_normal_train))
    detector.fit(X_normal_train)
    log.info(
        "Fit complete. threshold=%.6f",
        detector.threshold_ if detector.threshold_ is not None else float("nan"),
    )

    # ------------------------------------------------------------------
    # 4. Validation: FPR check on normal-only validation set
    # ------------------------------------------------------------------
    fpr = _compute_fpr(detector, X_normal_val)
    fpr_pass = fpr < fpr_threshold
    log.info(
        "Validation FPR=%.4f (threshold=%.2f) — %s",
        fpr,
        fpr_threshold,
        "PASS" if fpr_pass else "FAIL (FPR too high — consider retraining with more data)",
    )
    if not fpr_pass:
        log.warning(
            "%s on %s W%d: validation FPR %.4f exceeds %.2f. "
            "Model is saved but may need threshold re-calibration.",
            detector_name, dataset_name, window_sec, fpr, fpr_threshold,
        )

    # ------------------------------------------------------------------
    # 5. Evaluate on test set
    # ------------------------------------------------------------------
    log.info("Evaluating on %d test windows …", len(X_test))
    y_pred = detector.predict(X_test)

    test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
    test_precision = float(precision_score(y_test, y_pred, zero_division=0))
    test_recall = float(recall_score(y_test, y_pred, zero_division=0))

    log.info(
        "Test results — F1=%.4f  Precision=%.4f  Recall=%.4f",
        test_f1, test_precision, test_recall,
    )

    # ------------------------------------------------------------------
    # 6. Save model
    # ------------------------------------------------------------------
    model_filename = f"{dataset_name}_{detector_name}_W{window_sec}.pkl"
    model_path = MODELS_DIR / model_filename
    detector.save(model_path)
    log.info("Model saved → %s", model_path)

    # ------------------------------------------------------------------
    # 7. Append results CSV
    # ------------------------------------------------------------------
    results_csv = TABLES_DIR / "deep_train_results.csv"
    row = {
        "timestamp":      datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset":        dataset_name,
        "detector":       detector_name,
        "window_sec":     window_sec,
        "n_train":        len(X_normal_train),
        "n_val":          len(X_normal_val),
        "n_test":         len(X_test),
        "val_fpr":        round(fpr, 6),
        "fpr_pass":       int(fpr_pass),
        "test_f1":        round(test_f1, 6),
        "test_precision": round(test_precision, 6),
        "test_recall":    round(test_recall, 6),
        "model_path":     str(model_path),
    }
    _append_results_csv(results_csv, row)

    return model_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train a deep learning anomaly detector (LSTM_AE, AnomalyTransformer, "
            "TranAD) on windowed IIoT feature data and save the fitted model."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["skab", "pump", "metropt"],
        help="Dataset to use for training and evaluation.",
    )
    parser.add_argument(
        "--detector",
        required=True,
        choices=list(_DETECTOR_REGISTRY),
        help="Deep detector name.",
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        default=DEFAULT_WINDOW_SEC,
        help="Window size in seconds.",
    )
    parser.add_argument(
        "--fpr-threshold",
        type=float,
        default=0.05,
        help=(
            "Maximum acceptable false-positive rate on the normal validation set. "
            "A warning is logged (but execution continues) if this is exceeded."
        ),
    )

    args = parser.parse_args()

    saved_path = train_and_save(
        dataset_name=args.dataset,
        detector_name=args.detector,
        window_sec=args.window_sec,
        fpr_threshold=args.fpr_threshold,
    )

    print(f"Model saved to: {saved_path}")
