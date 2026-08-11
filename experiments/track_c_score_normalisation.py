"""
track_c_score_normalisation.py — Phase 2C

Tests whether min-max score normalisation fixes the Track C (few-shot) failure
where the synthetic ECOD score space is disjoint from the real target domain.

The core problem:
  - ECOD trained on synthetic data produces scores in range [167, ∞)
  - ECOD trained on real SKAB data produces scores in range [20, 200]
  - 10 SKAB-normal windows calibrate a threshold of ~400 on synthetic ECOD
  - Real test anomalies score ~150 → ALL flagged as normal → F1 = 0

Fix:
  - Before threshold adaptation, normalise all scores to [0, 1] using the
    99th percentile of training scores as the normalisation anchor.
  - This maps the score spaces to a common [0, 1] range so the 10-window
    calibration is valid.

This script:
  1. Loads each Track A (native) detector for SKAB and MetroPT
  2. Re-runs Track C with score normalisation
  3. Compares normalised vs raw Track C F1_PAK
  4. Saves results and figure

Usage:
    python experiments/track_c_score_normalisation.py

Output:
    results/tables/track_c_normalised.csv
    results/figures/fig_track_c_normalisation.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import (
    MODELS_DIR, TABLES_DIR, FIGURES_DIR, WINDOW_SIZES,
    CLASSICAL_DETECTORS, TRACK_C_NORMAL_WINDOWS, PA_K, RANDOM_SEED,
)
from models.base import AnomalyDetector

RESULTS_CSV = TABLES_DIR / "track_c_normalised.csv"

# Detectors evaluated in Track C (classical only, as in paper)
TRACK_C_DETECTORS = CLASSICAL_DETECTORS  # IF, LOF, OCSVM, ZScore, ECOD


def _pa_k_score(y_true: np.ndarray, y_pred: np.ndarray, k: float = PA_K) -> float:
    """
    Compute PA%K F1 score.
    An anomaly segment is 'detected' if at least K*100% of its windows are flagged.
    """
    # Find contiguous anomaly segments
    in_segment = False
    segment_total = 0
    segment_detected = 0
    tp_pak, fp, fn_pak = 0, 0, 0

    adjusted_pred = np.zeros_like(y_pred)

    i = 0
    n = len(y_true)
    while i < n:
        if y_true[i] == 1 and not in_segment:
            # Start of anomaly segment
            in_segment = True
            seg_start = i
            segment_total = 0
            segment_detected = 0

        if in_segment:
            segment_total += 1
            if y_pred[i] == 1:
                segment_detected += 1

        if in_segment and (i == n - 1 or y_true[i + 1] == 0):
            # End of segment
            coverage = segment_detected / segment_total if segment_total > 0 else 0
            if coverage >= k:
                # Segment detected — credit all anomaly windows in segment as TP
                adjusted_pred[seg_start:i + 1] = 1
            in_segment = False

        i += 1

    return float(f1_score(y_true, adjusted_pred, zero_division=0))


def normalise_scores(scores: np.ndarray, ref_scores: np.ndarray,
                     percentile: float = 99.0) -> np.ndarray:
    """
    Min-max normalise `scores` using `ref_scores` as the reference distribution.

    Maps to [0, 1] where:
      - 0 = minimum training score (most normal)
      - 1 = 99th percentile of training scores (strong anomaly signal)

    Scores above the 99th percentile are clipped to 1.
    """
    lo = float(ref_scores.min())
    hi = float(np.percentile(ref_scores, percentile))
    if hi <= lo:
        return np.zeros_like(scores, dtype=np.float32)
    normed = (scores - lo) / (hi - lo)
    return np.clip(normed, 0.0, 1.0).astype(np.float32)


def run_track_c_normalised(
    detector_name: str,
    dataset: str,
    window_sec: int,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Run Track C with score normalisation for a single (detector, dataset, window) triple.

    Returns dict with both raw and normalised metrics.
    """
    model_path = MODELS_DIR / f"{dataset}_{detector_name}_W{window_sec}.pkl"
    if not model_path.exists():
        return {}

    detector = AnomalyDetector.load(model_path)

    # Training scores (for normalisation anchor)
    train_scores = detector.score_samples(X_train)
    test_scores  = detector.score_samples(X_test)

    # Sample 10 "normal" windows from test set normal windows for Track C adaptation
    normal_mask = y_test == 0
    normal_idx = np.where(normal_mask)[0]
    if len(normal_idx) < TRACK_C_NORMAL_WINDOWS:
        return {}

    rng = np.random.RandomState(RANDOM_SEED)
    adapt_idx = rng.choice(normal_idx, size=TRACK_C_NORMAL_WINDOWS, replace=False)
    X_adapt = X_test[adapt_idx]
    adapt_scores = test_scores[adapt_idx]

    # ── Raw Track C (existing approach) ──
    raw_thresh = float(np.percentile(adapt_scores, 95))
    y_pred_raw = (test_scores >= raw_thresh).astype(int)
    f1_raw     = f1_score(y_test, y_pred_raw, zero_division=0)
    f1pak_raw  = _pa_k_score(y_test, y_pred_raw)

    # ── Normalised Track C ──
    # Normalise using training scores as reference
    norm_train  = normalise_scores(train_scores, train_scores)
    norm_test   = normalise_scores(test_scores, train_scores)
    norm_adapt  = norm_test[adapt_idx]

    norm_thresh = float(np.percentile(norm_adapt, 95))
    y_pred_norm = (norm_test >= norm_thresh).astype(int)
    f1_norm     = f1_score(y_test, y_pred_norm, zero_division=0)
    f1pak_norm  = _pa_k_score(y_test, y_pred_norm)

    return {
        "detector":    detector_name,
        "dataset":     dataset,
        "window_sec":  window_sec,
        # Raw
        "f1_raw":      round(f1_raw,    4),
        "f1pak_raw":   round(f1pak_raw, 4),
        "thresh_raw":  round(raw_thresh, 4),
        # Normalised
        "f1_norm":     round(f1_norm,    4),
        "f1pak_norm":  round(f1pak_norm, 4),
        "thresh_norm": round(norm_thresh, 4),
        # Delta
        "f1_delta":    round(f1_norm    - f1_raw,    4),
        "f1pak_delta": round(f1pak_norm - f1pak_raw, 4),
        # Score space diagnostics
        "train_score_p99":   round(float(np.percentile(train_scores, 99)), 4),
        "adapt_score_mean":  round(float(adapt_scores.mean()), 4),
        "norm_adapt_mean":   round(float(norm_adapt.mean()), 4),
    }


def main():
    print(f"\n{'='*70}")
    print("  Phase 2C: Track C Score Normalisation Experiment")
    print(f"{'='*70}\n")

    rows = []

    for ds_name, loader_fn in [("skab", _load_skab), ("metropt", _load_metropt)]:
        for w in WINDOW_SIZES:
            try:
                X_train, X_val, X_test, y_test = loader_fn(w)
            except Exception as e:
                print(f"  [SKIP] {ds_name} W={w}: data load failed — {e}")
                continue

            # Combine train+val as the "training pool" for normalisation anchor
            X_all_train = np.vstack([X_train, X_val])

            for det in TRACK_C_DETECTORS:
                result = run_track_c_normalised(
                    det, ds_name, w, X_all_train, X_test, y_test
                )
                if not result:
                    continue
                rows.append(result)
                print(
                    f"  {ds_name:8s} {det:8s} W={w:2d}  "
                    f"raw_F1PAK={result['f1pak_raw']:.4f}  "
                    f"norm_F1PAK={result['f1pak_norm']:.4f}  "
                    f"Δ={result['f1pak_delta']:+.4f}"
                )

    if not rows:
        print("  [ERROR] No results — check models exist.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  Saved: {RESULTS_CSV}")

    # Summary
    improved = (df["f1pak_delta"] > 0.01).sum()
    total = len(df)
    mean_delta = df["f1pak_delta"].mean()

    print(f"\n  Summary:")
    print(f"    {improved}/{total} cases improved by normalisation (Δ > 0.01)")
    print(f"    Mean F1_PAK delta: {mean_delta:+.4f}")

    # ECOD-specific (the main failure case)
    ecod = df[df["detector"] == "ECOD"]
    if not ecod.empty:
        print(f"\n  ECOD specifically (score-space disjointness case):")
        for _, row in ecod.iterrows():
            print(f"    {row['dataset']:8s} W={row['window_sec']:2d}  "
                  f"raw={row['f1pak_raw']:.4f} → norm={row['f1pak_norm']:.4f}  "
                  f"thresh: {row['thresh_raw']:.1f} → {row['thresh_norm']:.3f}")

    _plot_normalisation(df)

    print(f"\n{'='*70}")
    print("  Track C normalisation experiment complete.")
    print(f"{'='*70}\n")


def _load_skab(window_sec):
    from data.skab.loader import load_skab_for_training
    return load_skab_for_training(window_sec)


def _load_metropt(window_sec):
    from data.metropt.loader import load_metropt_for_training
    return load_metropt_for_training(window_sec)


def _plot_normalisation(df: pd.DataFrame):
    """Grouped bar chart: raw vs normalised F1_PAK for ECOD and ZScore."""
    focus = df[df["detector"].isin(["ECOD", "ZScore", "IF"])].copy()
    if focus.empty:
        return

    datasets = focus["dataset"].unique()
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 3.8), sharey=False, squeeze=False)
    axes = axes[0]

    C_RAW  = "#C62828"
    C_NORM = "#1565C0"

    for ax, ds in zip(axes, datasets):
        sub = focus[focus["dataset"] == ds].sort_values(["detector", "window_sec"])
        dets = sub["detector"].unique()

        x = np.arange(len(dets))
        bw = 0.35

        raw_vals  = [sub[sub["detector"] == d]["f1pak_raw"].mean()  for d in dets]
        norm_vals = [sub[sub["detector"] == d]["f1pak_norm"].mean() for d in dets]

        ax.bar(x - bw/2, raw_vals,  bw, color=C_RAW,  label="Raw Track C", alpha=0.85)
        ax.bar(x + bw/2, norm_vals, bw, color=C_NORM, label="Normalised Track C", alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(dets, fontsize=9)
        ax.set_title(ds.upper(), fontweight="bold")
        ax.set_ylabel("Mean F1_PAK (across windows)")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.set_ylim(0, max(0.1, max(norm_vals + raw_vals) * 1.2))
        ax.legend(fontsize=7)

        # Delta annotations
        for i, (r, n) in enumerate(zip(raw_vals, norm_vals)):
            d = n - r
            if abs(d) > 0.005:
                ax.annotate(f"{d:+.3f}", (i + bw/2, n), fontsize=6.5,
                           ha="center", va="bottom",
                           color=C_NORM if d > 0 else C_RAW)

    fig.suptitle("Track C: Score Normalisation Effect on F1_PAK", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = FIGURES_DIR / "fig_track_c_normalisation.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {out}")


if __name__ == "__main__":
    main()
