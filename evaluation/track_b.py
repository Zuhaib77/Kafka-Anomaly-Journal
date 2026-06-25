"""
Track B — ZERO-SHOT TRANSFER.
Model pre-trained on synthetic data is evaluated on a real dataset without
any adaptation.  The threshold learned during synthetic training is used as-is.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.config import (
    ALL_DETECTORS,
    MODELS_DIR,
    RANDOM_SEED,
    SYNTHETIC_MODEL_PREFIX,
    TABLES_DIR,
    WINDOW_SIZES,
)
from data.skab.loader import load_skab_for_training
from data.metropt.loader import load_metropt_for_training
from models.base import AnomalyDetector
from evaluation.metrics import compute_all_metrics, bootstrap_ci

logger = logging.getLogger(__name__)

_DATASET_LOADERS = {
    "skab":    load_skab_for_training,
    "metropt": load_metropt_for_training,
}

TRACK_B_CSV = TABLES_DIR / "track_b_results.csv"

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

def run_track_b(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
    n_bootstrap: int = 1000,
) -> dict:
    """
    Zero-shot transfer: evaluate synthetic-pretrained model on a real dataset.

    The threshold calibrated on synthetic normal data is preserved and used
    directly on target-domain test windows — no adaptation of any kind.

    Parameters
    ----------
    dataset_name  : target dataset, one of 'skab', 'pump'
    detector_name : detector key matching config.ALL_DETECTORS
    window_sec    : window size in seconds (must match saved model filename)
    n_bootstrap   : bootstrap replicates for CIs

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

    # --- Load synthetic pretrained model ------------------------------------
    prefix = SYNTHETIC_MODEL_PREFIX.get(dataset_name, "synthetic")
    model_path = MODELS_DIR / f"{prefix}_{detector_name}_W{window_sec}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Track B (zero-shot) model not found: {model_path}\n"
            f"Train on synthetic data first: python -m training.train_synthetic --all"
            + (f" --n-channels 15 --prefix synthetic_metropt" if dataset_name == "metropt" else "")
        )
    logger.info("[Track B] Loading synthetic model: %s", model_path)
    detector: AnomalyDetector = AnomalyDetector.load(model_path)

    # Threshold must already be set from synthetic training
    if detector.threshold_ is None:
        raise RuntimeError(
            f"Loaded model {model_path} has no threshold_ set. "
            "Ensure set_threshold_percentile() was called during synthetic training."
        )
    logger.info("[Track B] Using threshold from synthetic training: %.6f", detector.threshold_)

    # --- Load real test data ------------------------------------------------
    loader = _DATASET_LOADERS[dataset_name]
    _, _, X_test, y_test = loader(window_sec=window_sec)
    logger.info(
        "[Track B] %s %s W%d — X_test: %s  anomaly_rate: %.1f%%",
        dataset_name, detector_name, window_sec,
        X_test.shape, 100.0 * y_test.mean(),
    )

    # --- Compute scores and metrics (threshold used AS-IS) -----------------
    scores = detector.score_samples(X_test)
    thresh  = float(np.ravel([detector.threshold_])[0])
    metrics = compute_all_metrics(y_test, scores, thresh)
    ci      = bootstrap_ci(y_test, scores, threshold=thresh, n_bootstrap=n_bootstrap)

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
        "[Track B] Result — F1_PAK: %.4f [%.4f, %.4f]  F1_PA: %.4f  ROC-AUC: %.4f",
        result["f1_pak"],  result["f1_pak_lo"],  result["f1_pak_hi"],
        result["f1_pa"],   result["roc_auc"],
    )
    return result


# ---------------------------------------------------------------------------
# CSV helper
# ---------------------------------------------------------------------------

def _append_to_csv(result: dict, csv_path: Path = TRACK_B_CSV) -> None:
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
        description="Track B — zero-shot transfer (synthetic -> real dataset)."
    )
    parser.add_argument(
        "--dataset",
        choices=list(_DATASET_LOADERS) + ["all"],
        default="skab",
        help="Target real dataset (default: skab).",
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
            f"results to {TRACK_B_CSV}."
        ),
    )
    return parser.parse_args(argv)


def _run_all(dataset_filter: str | None = None, n_bootstrap: int = 1000) -> None:
    if dataset_filter and dataset_filter != "all":
        datasets = [dataset_filter]
    else:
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
                    result = run_track_b(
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
        f"\nTrack B complete — {done - skipped}/{total} succeeded. "
        f"Results saved to {TRACK_B_CSV}"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    args = _parse_args()

    if args.all:
        _run_all(dataset_filter=args.dataset, n_bootstrap=args.n_bootstrap)
    else:
        result = run_track_b(
            args.dataset, args.detector, args.window_sec, args.n_bootstrap
        )
        _append_to_csv(result)
        print(
            f"Track B | {args.dataset} / {args.detector} / W{args.window_sec}\n"
            f"  ROC-AUC : {result['roc_auc']:.4f}  PR-AUC: {result['pr_auc']:.4f}\n"
            f"  F1_win  : {result['f1_window']:.4f} [{result['f1_window_lo']:.4f}, {result['f1_window_hi']:.4f}]\n"
            f"  F1_PA   : {result['f1_pa']:.4f} [{result['f1_pa_lo']:.4f}, {result['f1_pa_hi']:.4f}]\n"
            f"  F1_PAK  : {result['f1_pak']:.4f} [{result['f1_pak_lo']:.4f}, {result['f1_pak_hi']:.4f}]"
        )
