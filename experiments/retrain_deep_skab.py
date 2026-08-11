"""
Re-train the deep sequence models (LSTM_AE, AnomalyTransformer, TranAD) on SKAB
with the corrected overlapping-window training data, re-evaluate Track A, and
merge the fresh rows into a DE-DUPLICATED track_a_results.csv.

Fixes audit findings C1 (deep models were trained on ~250 windows -> 0.9% recall)
and M4 (duplicate rows in track_a_results.csv).

Run:  .venv/bin/python -m experiments.retrain_deep_skab
"""
from __future__ import annotations
import csv
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.train_deep_raw import train_deep_raw, _RAW_DEEP_DETECTORS
from evaluation.track_a import run_track_a, _CSV_FIELDNAMES, TRACK_A_CSV

logging.basicConfig(level=logging.WARNING, format="%(message)s")
WINDOWS = [5, 10, 30, 60]
DEEP = set(_RAW_DEEP_DETECTORS)


def main() -> None:
    # ---- 1. Retrain all deep models on SKAB --------------------------------
    print("=== Retraining deep models on SKAB (overlapping-window data) ===", flush=True)
    for det in _RAW_DEEP_DETECTORS:
        for W in WINDOWS:
            print(f"  train {det} W{W} ...", flush=True)
            train_deep_raw("skab", det, W)

    # ---- 2. Re-evaluate Track A for the deep models ------------------------
    print("=== Re-evaluating Track A (deep, SKAB) ===", flush=True)
    new_rows = []
    for det in _RAW_DEEP_DETECTORS:
        for W in WINDOWS:
            r = run_track_a("skab", det, W, n_bootstrap=500)
            new_rows.append({k: r.get(k, "") for k in _CSV_FIELDNAMES})
            print(f"  {det:20s} W{W:>2}: F1_PAK={r['f1_pak']:.3f}  "
                  f"F1_PA={r['f1_pa']:.3f}  ROC={r['roc_auc']:.3f}  "
                  f"recall={r['recall_window']:.3f}", flush=True)

    # ---- 3. Merge into a de-duplicated CSV ---------------------------------
    existing = list(csv.DictReader(open(TRACK_A_CSV)))
    seen, kept = set(), []
    for r in existing:
        # drop the stale skab deep rows (they will be replaced)
        if r["dataset"] == "skab" and r["detector"] in DEEP:
            continue
        key = (r["dataset"], r["detector"], r["window_sec"])
        if key in seen:        # de-duplicate everything else (fixes M4)
            continue
        seen.add(key)
        kept.append({k: r.get(k, "") for k in _CSV_FIELDNAMES})
    kept.extend(new_rows)

    with open(TRACK_A_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(kept)

    print(f"=== Wrote {len(kept)} de-duplicated rows to {TRACK_A_CSV} ===", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
