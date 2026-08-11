"""
Evaluate RRCF on Track A for both datasets × all window sizes.
Appends results to track_a_results.csv.

Usage:
    python experiments/eval_rrcf.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.track_a import run_track_a, _append_to_csv, TRACK_A_CSV
from pipeline.config import WINDOW_SIZES

DETECTOR = "RRCF"
DATASETS = ["skab", "metropt"]


def main():
    print(f"=== Evaluating {DETECTOR} on Track A ===")
    print(f"Results will be appended to: {TRACK_A_CSV}")

    for dataset in DATASETS:
        for w in WINDOW_SIZES:
            print(f"\n--- {dataset} / {DETECTOR} / W={w}s ---")
            try:
                result = run_track_a(dataset, DETECTOR, w, n_bootstrap=500)
                _append_to_csv(result)
                print(
                    f"  F1_PAK: {result['f1_pak']:.4f}  "
                    f"F1_PA: {result['f1_pa']:.4f}  "
                    f"ROC-AUC: {result['roc_auc']:.4f}"
                )
            except Exception as e:
                print(f"  ERROR: {e}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
