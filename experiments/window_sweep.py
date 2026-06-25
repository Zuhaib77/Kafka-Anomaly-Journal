"""
Window size sensitivity experiment.

Runs all detectors × all window sizes × all datasets for all three evaluation tracks.
Saves one CSV per (track, dataset, window_sec) combination to results/tables/.

Usage:
    python -m experiments.window_sweep --track a --dataset skab
    python -m experiments.window_sweep --track all --dataset all
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.config import (
    WINDOW_SIZES, ALL_DETECTORS, TABLES_DIR, MODELS_DIR,
    CLASSICAL_DETECTORS, ONLINE_DETECTORS, DEEP_DETECTORS,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _load_detector(dataset: str, detector_name: str, window_sec: int):
    from models.base import AnomalyDetector
    path = MODELS_DIR / f"{dataset}_{detector_name}_W{window_sec}.pkl"
    if not path.exists():
        log.warning(f"Model not found: {path} — skipping")
        return None
    return AnomalyDetector.load(path)


def _load_test_data(dataset: str, window_sec: int):
    if dataset == "skab":
        from data.skab.loader import load_skab_for_training
        _, _, X_test, y_test = load_skab_for_training(window_sec=window_sec)
    elif dataset == "pump":
        from data.pump_sensor.loader import load_pump_for_training
        _, _, X_test, y_test = load_pump_for_training(window_sec=window_sec)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return X_test, y_test


def _load_normal_few(dataset: str, window_sec: int, n: int = 10):
    if dataset == "skab":
        from data.skab.loader import load_skab_for_training
        _, X_normal_val, _, _ = load_skab_for_training(window_sec=window_sec)
    elif dataset == "pump":
        from data.pump_sensor.loader import load_pump_for_training
        _, X_normal_val, _, _ = load_pump_for_training(window_sec=window_sec)
    return X_normal_val[:n]


def run_one(track: str, dataset: str, detector_name: str, window_sec: int) -> dict | None:
    from evaluation.metrics import compute_all_metrics

    # For Track B/C, model is pretrained on synthetic
    model_prefix = "synthetic" if track in ("b", "c") else dataset
    det = _load_detector(model_prefix, detector_name, window_sec)
    if det is None:
        return None

    X_test, y_test = _load_test_data(dataset, window_sec)
    if y_test is None or len(X_test) == 0:
        log.warning(f"No test data for {dataset} W={window_sec}s")
        return None

    if track == "c":
        X_adapt = _load_normal_few(dataset, window_sec)
        det.adapt_threshold(X_adapt, percentile=95.0)

    scores = det.score_samples(X_test)
    metrics = compute_all_metrics(y_true=y_test, y_score=scores, threshold=det.threshold_)

    return {
        "track":       track.upper(),
        "dataset":     dataset,
        "detector":    detector_name,
        "window_sec":  window_sec,
        **metrics,
    }


def run_sweep(
    tracks: list[str],
    datasets: list[str],
    detectors: list[str],
    window_sizes: list[int],
) -> pd.DataFrame:
    rows = []
    total = len(tracks) * len(datasets) * len(detectors) * len(window_sizes)
    done = 0

    for track in tracks:
        for dataset in datasets:
            for window_sec in window_sizes:
                for det_name in detectors:
                    result = run_one(track, dataset, det_name, window_sec)
                    if result:
                        rows.append(result)
                    done += 1
                    if done % 10 == 0:
                        log.info(f"Progress: {done}/{total}")

    df = pd.DataFrame(rows)
    if df.empty:
        log.warning("No results — are models trained? Run make train first.")
        return df

    out = TABLES_DIR / "window_sweep_results.csv"
    df.to_csv(out, index=False)
    log.info(f"Saved {len(df)} result rows to {out}")

    # Print summary
    if not df.empty:
        summary = df.groupby(["track", "detector"])["f1_pak"].mean().unstack("track")
        print("\n=== Window Sweep Summary (mean F1_PAK across windows + datasets) ===")
        print(summary.round(4).to_string())

    return df


def main():
    parser = argparse.ArgumentParser(description="Window size sensitivity sweep")
    parser.add_argument("--track",    default="all",  choices=["a","b","c","all"])
    parser.add_argument("--dataset",  default="all",  choices=["skab","pump","all"])
    parser.add_argument("--detector", default="all",  help="detector name or 'all'")
    parser.add_argument("--window",   type=int, nargs="+", default=WINDOW_SIZES)
    args = parser.parse_args()

    tracks   = ["a","b","c"] if args.track == "all" else [args.track]
    datasets = ["skab","pump"] if args.dataset == "all" else [args.dataset]
    dets     = ALL_DETECTORS if args.detector == "all" else [args.detector]
    dets     = [d for d in dets if d != "Ensemble"]   # Ensemble needs all others fitted first

    run_sweep(tracks, datasets, dets, args.window)


if __name__ == "__main__":
    main()
