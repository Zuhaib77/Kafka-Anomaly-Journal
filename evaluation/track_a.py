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
from data.skab.loader import load_skab_for_training
from data.pump_sensor.loader import load_pump_for_training
from models.base import AnomalyDetector
from evaluation.metrics import compute_all_metrics, bootstrap_ci

logger = logging.getLogger(__name__)

_DATASET_LOADERS = {
    "skab": load_skab_for_training,
    "pump": load_pump_for_training,
}

TRACK_A_CSV = TABLES_DIR / "track_a_results.csv"

_CSV_FIELDNAMES = [
    "dataset", "detector", "window_sec",
    "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi",
    "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi",
    "f1", "f1_ci_lo", "f1_ci_hi",
    "precision", "recall",
    "accuracy",
    "pa_f1",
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

    # --- Load test data -----------------------------------------------------
    loader = _DATASET_LOADERS[dataset_name]
    _, _, X_test, y_test = loader(window_sec=window_sec)
    logger.info(
        "[Track A] %s %s W%d — X_test: %s  anomaly_rate: %.1f%%",
        dataset_name, detector_name, window_sec,
        X_test.shape, 100.0 * y_test.mean(),
    )

    # --- Compute scores and metrics ----------------------------------------
    scores = detector.score_samples(X_test)
    y_pred = detector.predict(X_test)

    metrics = compute_all_metrics(y_test, y_pred, scores)

    # Bootstrap CIs for the three main metrics
    rng = np.random.default_rng(RANDOM_SEED)
    ci_roc = bootstrap_ci(y_test, scores, metric="roc_auc", n_bootstrap=n_bootstrap, rng=rng)
    ci_pr  = bootstrap_ci(y_test, scores, metric="pr_auc",  n_bootstrap=n_bootstrap, rng=rng)
    ci_f1  = bootstrap_ci(y_test, y_pred, metric="f1",      n_bootstrap=n_bootstrap, rng=rng)

    result = {
        "dataset":        dataset_name,
        "detector":       detector_name,
        "window_sec":     window_sec,
        "roc_auc":        metrics.get("roc_auc"),
        "roc_auc_ci_lo":  ci_roc[0],
        "roc_auc_ci_hi":  ci_roc[1],
        "pr_auc":         metrics.get("pr_auc"),
        "pr_auc_ci_lo":   ci_pr[0],
        "pr_auc_ci_hi":   ci_pr[1],
        "f1":             metrics.get("f1"),
        "f1_ci_lo":       ci_f1[0],
        "f1_ci_hi":       ci_f1[1],
        "precision":      metrics.get("precision"),
        "recall":         metrics.get("recall"),
        "accuracy":       metrics.get("accuracy"),
        "pa_f1":          metrics.get("pa_f1"),
    }

    logger.info(
        "[Track A] Result — ROC-AUC: %.4f [%.4f, %.4f]  F1: %.4f [%.4f, %.4f]",
        result["roc_auc"], result["roc_auc_ci_lo"], result["roc_auc_ci_hi"],
        result["f1"],      result["f1_ci_lo"],      result["f1_ci_hi"],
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
        choices=list(_DATASET_LOADERS),
        default="skab",
        help="Dataset to evaluate on (default: skab).",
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
            f"  ROC-AUC : {result['roc_auc']:.4f} "
            f"[{result['roc_auc_ci_lo']:.4f}, {result['roc_auc_ci_hi']:.4f}]\n"
            f"  PR-AUC  : {result['pr_auc']:.4f} "
            f"[{result['pr_auc_ci_lo']:.4f}, {result['pr_auc_ci_hi']:.4f}]\n"
            f"  F1      : {result['f1']:.4f} "
            f"[{result['f1_ci_lo']:.4f}, {result['f1_ci_hi']:.4f}]\n"
            f"  PA-F1   : {result['pa_f1']:.4f}"
        )
