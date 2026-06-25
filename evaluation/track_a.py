"""
Track A — NATIVE evaluation.
Train and test on the SAME dataset (in-distribution).
The model was trained and saved by the training pipeline; this module loads it
and computes all evaluation metrics with bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup — allow running as a script from any working directory
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.config import (
    ALL_DETECTORS,
    MODELS_DIR,
    RANDOM_SEED,
    TABLES_DIR,
    WINDOW_SIZES,
)
from data.skab.loader import load_skab_for_training, load_skab_raw_for_training
from data.metropt.loader import load_metropt_for_training, load_metropt_raw_for_training
from models.base import AnomalyDetector
from evaluation.metrics import compute_all_metrics, bootstrap_ci

logger = logging.getLogger(__name__)

_DATASET_LOADERS = {
    "skab":    load_skab_for_training,
    "metropt": load_metropt_for_training,
}

TRACK_A_CSV = TABLES_DIR / "track_a_results.csv"

_CSV_FIELDNAMES = [
    "dataset", "detector", "window_sec",
    "f1_window", "f1_window_lo", "f1_window_hi",
    "f1_pa",    "f1_pa_lo",    "f1_pa_hi",
    "f1_pak",   "f1_pak_lo",   "f1_pak_hi",
    "roc_auc",  "pr_auc",
    "precision_window", "recall_window",
    "threshold_used",
]


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def run_track_a(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
    n_bootstrap: int = 1000,
) -> dict:
    """
    Evaluate a saved native model on its own dataset (in-distribution).

    Parameters
    ----------
    dataset_name  : one of 'skab', 'pump'
    detector_name : detector key matching config.ALL_DETECTORS
    window_sec    : window size in seconds (must match saved model filename)
    n_bootstrap   : number of bootstrap replicates for CIs

    Returns
    -------
    dict with keys: dataset, detector, window_sec, and all metric scalars
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in _DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Valid choices: {list(_DATASET_LOADERS)}"
        )

    # --- Load saved model ---------------------------------------------------
    model_path = MODELS_DIR / f"{dataset_name}_{detector_name}_W{window_sec}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Track A model not found: {model_path}\n"
            "Run the training pipeline first."
        )
    logger.info("[Track A] Loading model: %s", model_path)
    detector: AnomalyDetector = AnomalyDetector.load(model_path)

    # --- Load data (feature or raw mode) -----------------------------------
    input_mode = getattr(detector, "input_mode", "feature")
    _raw_loaders = {"skab": load_skab_raw_for_training, "metropt": load_metropt_raw_for_training}
    if input_mode == "raw" and dataset_name in _raw_loaders:
        _, X_normal_val_raw, X_test_raw, y_test = _raw_loaders[dataset_name](window_sec=window_sec)
        raw_W = getattr(detector, "_raw_W", window_sec)
        raw_C = getattr(detector, "_raw_C", None) or X_normal_val_raw.shape[2]
        # LSTM_AE uses 3D (N, W, C); AT and TranAD use 2D (N, W*C)
        from models.deep.lstm_ae import LSTMAutoencoder
        if isinstance(detector, LSTMAutoencoder):
            X_normal_val = X_normal_val_raw
            X_test = X_test_raw
        else:
            X_normal_val = X_normal_val_raw.reshape(len(X_normal_val_raw), raw_W * raw_C)
            X_test = X_test_raw.reshape(len(X_test_raw), raw_W * raw_C)
    else:
        loader = _DATASET_LOADERS[dataset_name]
        _, X_normal_val, X_test, y_test = loader(window_sec=window_sec)

    logger.info(
        "[Track A] %s %s W%d — X_test: %s  anomaly_rate: %.1f%%",
        dataset_name, detector_name, window_sec,
        X_test.shape, 100.0 * y_test.mean(),
    )

    # Re-calibrate threshold on held-out normal validation windows.
    # More reliable than the training-time threshold (score scale can shift).
    if len(X_normal_val) > 0:
        detector.adapt_threshold(X_normal_val, percentile=95.0)
        logger.info("[Track A] Recalibrated threshold on X_normal_val: %.6f", detector.threshold_)

    # --- Compute scores and metrics ----------------------------------------
    scores = detector.score_samples(X_test)

    metrics = compute_all_metrics(y_test, scores, float(np.ravel([detector.threshold_])[0]))

    # Bootstrap CIs — one call returns CI dicts for all three F1 protocols
    thresh = float(np.ravel([detector.threshold_])[0])
    ci = bootstrap_ci(y_test, scores, threshold=thresh, n_bootstrap=n_bootstrap)

    result = {
        "dataset":          dataset_name,
        "detector":         detector_name,
        "window_sec":       window_sec,
        "f1_window":        metrics.get("f1_window"),
        "f1_window_lo":     ci.get("f1_window_ci", {}).get("lower"),
        "f1_window_hi":     ci.get("f1_window_ci", {}).get("upper"),
        "f1_pa":            metrics.get("f1_pa"),
        "f1_pa_lo":         ci.get("f1_pa_ci", {}).get("lower"),
        "f1_pa_hi":         ci.get("f1_pa_ci", {}).get("upper"),
        "f1_pak":           metrics.get("f1_pak"),
        "f1_pak_lo":        ci.get("f1_pak_ci", {}).get("lower"),
        "f1_pak_hi":        ci.get("f1_pak_ci", {}).get("upper"),
        "roc_auc":          metrics.get("roc_auc"),
        "pr_auc":           metrics.get("pr_auc"),
        "precision_window": metrics.get("precision_window"),
        "recall_window":    metrics.get("recall_window"),
        "threshold_used":   metrics.get("threshold_used"),
    }

    logger.info(
        "[Track A] Result — F1_PAK: %.4f [%.4f, %.4f]  F1_PA: %.4f  ROC-AUC: %.4f",
        result["f1_pak"],    result["f1_pak_lo"],  result["f1_pak_hi"],
        result["f1_pa"],     result["roc_auc"],
    )
    return result


# ---------------------------------------------------------------------------
# CSV helper
# ---------------------------------------------------------------------------

def _append_to_csv(result: dict, csv_path: Path = TRACK_A_CSV) -> None:
    """Append one result row to the CSV, writing a header if the file is new."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({k: result.get(k, "") for k in _CSV_FIELDNAMES})


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Track A — native (in-distribution) evaluation."
    )
    parser.add_argument(
        "--dataset",
        choices=list(_DATASET_LOADERS) + ["all"],
        default="skab",
        help="Dataset to evaluate on, or 'all' for both (default: skab).",
    )
    parser.add_argument(
        "--detector",
        choices=ALL_DETECTORS,
        default="IF",
        help="Detector name (default: IF).",
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        default=30,
        dest="window_sec",
        help="Window size in seconds (default: 30).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        dest="n_bootstrap",
        help="Bootstrap replicates for CIs (default: 1000).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=(
            "Run all detector x dataset x window combinations and save "
            f"results to {TRACK_A_CSV}."
        ),
    )
    return parser.parse_args(argv)


def _run_all(n_bootstrap: int = 1000) -> None:
    """Run every detector x dataset x window_sec combination."""
    datasets  = list(_DATASET_LOADERS)
    detectors = ALL_DETECTORS
    windows   = WINDOW_SIZES

    total   = len(datasets) * len(detectors) * len(windows)
    done    = 0
    skipped = 0

    for dataset_name in datasets:
        for detector_name in detectors:
            for window_sec in windows:
                done += 1
                try:
                    result = run_track_a(
                        dataset_name, detector_name, window_sec, n_bootstrap
                    )
                    _append_to_csv(result)
                    print(
                        f"[{done}/{total}] {dataset_name} / {detector_name} / "
                        f"W{window_sec} — ROC-AUC: {result['roc_auc']:.4f}"
                    )
                except FileNotFoundError as exc:
                    skipped += 1
                    logger.warning("Skipping (model not found): %s", exc)
                except Exception as exc:
                    skipped += 1
                    logger.error(
                        "Error for %s/%s/W%d: %s",
                        dataset_name, detector_name, window_sec, exc,
                        exc_info=True,
                    )

    print(
        f"\nTrack A complete — {done - skipped}/{total} succeeded. "
        f"Results saved to {TRACK_A_CSV}"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    args = _parse_args()

    if args.all:
        _run_all(n_bootstrap=args.n_bootstrap)
    else:
        result = run_track_a(
            args.dataset, args.detector, args.window_sec, args.n_bootstrap
        )
        _append_to_csv(result)
        print(
            f"Track A | {args.dataset} / {args.detector} / W{args.window_sec}\n"
            f"  ROC-AUC : {result['roc_auc']:.4f}  PR-AUC: {result['pr_auc']:.4f}\n"
            f"  F1_win  : {result['f1_window']:.4f} [{result['f1_window_lo']:.4f}, {result['f1_window_hi']:.4f}]\n"
            f"  F1_PA   : {result['f1_pa']:.4f} [{result['f1_pa_lo']:.4f}, {result['f1_pa_hi']:.4f}]\n"
            f"  F1_PAK  : {result['f1_pak']:.4f} [{result['f1_pak_lo']:.4f}, {result['f1_pak_hi']:.4f}]"
        )
