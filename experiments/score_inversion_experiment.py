"""
score_inversion_experiment.py — Phase 1C

Tests whether inverting deep model anomaly scores improves detection on SKAB.

SKAB's valve-closure faults produce plateau signals (constant/slowly drifting).
Reconstruction-based detectors assign LOW reconstruction error to these smooth
anomaly segments → they score anomalies BELOW normals → systematic inversion.

This script:
  1. Loads each trained deep model (LSTM_AE, AnomalyTransformer, TranAD)
  2. Scores the test set normally (higher = more anomalous)
  3. Scores with INVERTED logic (lower = more anomalous)
  4. Reports F1 for both and the delta

Usage:
    python experiments/score_inversion_experiment.py

Output:
    results/tables/score_inversion_results.csv
    results/figures/fig_score_inversion.pdf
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
    MODELS_DIR, TABLES_DIR, FIGURES_DIR, WINDOW_SIZES, DEEP_DETECTORS,
)
from models.base import AnomalyDetector
from data.skab.loader import load_skab_raw_for_training

RESULTS_CSV = TABLES_DIR / "score_inversion_results.csv"


def _match_shape(X: np.ndarray, expected_features: int, det_name: str):
    """Reshape raw (N, W, C) data to match the model's expected input.

    LSTM_AE: expects (N, W, C) → 3D, n_features_in_ = C
    AT/TranAD: expects (N, W*C) → 2D flattened, n_features_in_ = W*C
    """
    if X.ndim == 3:
        N, W, C = X.shape
        if expected_features == C:
            # LSTM_AE: pass 3D directly
            return X
        elif expected_features == W * C:
            # AT/TranAD: flatten to 2D
            return X.reshape(N, -1)
        else:
            return None
    elif X.ndim == 2:
        if X.shape[1] == expected_features:
            return X
        return None
    return None


def _evaluate_both_directions(
    detector: AnomalyDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_normal_val: np.ndarray,
) -> dict:
    """Score test set with normal and inverted thresholds."""
    scores = detector.score_samples(X_test)
    normal_scores = detector.score_samples(X_normal_val)

    # ── Normal direction: higher score = anomaly ──
    thresh_normal = float(np.percentile(normal_scores, 99))
    y_pred_normal = (scores >= thresh_normal).astype(int)
    f1_normal = f1_score(y_test, y_pred_normal, zero_division=0)
    prec_normal = precision_score(y_test, y_pred_normal, zero_division=0)
    rec_normal = recall_score(y_test, y_pred_normal, zero_division=0)

    # ── Inverted direction: lower score = anomaly ──
    # Invert scores: new_score = max(scores) - score
    inv_scores = scores.max() - scores
    inv_normal_scores = normal_scores.max() - normal_scores
    thresh_inv = float(np.percentile(inv_normal_scores, 99))
    y_pred_inv = (inv_scores >= thresh_inv).astype(int)
    f1_inv = f1_score(y_test, y_pred_inv, zero_division=0)
    prec_inv = precision_score(y_test, y_pred_inv, zero_division=0)
    rec_inv = recall_score(y_test, y_pred_inv, zero_division=0)

    # Score distribution analysis
    normal_mask = y_test == 0
    anomaly_mask = y_test == 1
    mean_score_normal = float(scores[normal_mask].mean()) if normal_mask.sum() > 0 else 0
    mean_score_anomaly = float(scores[anomaly_mask].mean()) if anomaly_mask.sum() > 0 else 0

    return {
        "f1_normal": round(f1_normal, 4),
        "prec_normal": round(prec_normal, 4),
        "rec_normal": round(rec_normal, 4),
        "f1_inverted": round(f1_inv, 4),
        "prec_inverted": round(prec_inv, 4),
        "rec_inverted": round(rec_inv, 4),
        "f1_delta": round(f1_inv - f1_normal, 4),
        "mean_score_normal_windows": round(mean_score_normal, 6),
        "mean_score_anomaly_windows": round(mean_score_anomaly, 6),
        "inversion_confirmed": mean_score_anomaly < mean_score_normal,
    }


def main():
    print(f"\n{'='*70}")
    print("  Phase 1C: Deep Model Score Inversion Experiment")
    print(f"{'='*70}\n")

    rows = []

    for window_sec in WINDOW_SIZES:
        print(f"  Window {window_sec}s ...")
        try:
            X_train, X_val, X_test, y_test = load_skab_raw_for_training(window_sec)
        except Exception as e:
            print(f"    [SKIP] Data load failed: {e}")
            continue

        for det_name in DEEP_DETECTORS:
            model_path = MODELS_DIR / f"skab_{det_name}_W{window_sec}.pkl"
            if not model_path.exists():
                print(f"    [SKIP] {det_name} W={window_sec}: model not found")
                continue

            try:
                detector = AnomalyDetector.load(model_path)

                # Reshape data to match what each model expects
                n_feat = detector.n_features_in_
                X_test_m = _match_shape(X_test, n_feat, det_name)
                X_val_m = _match_shape(X_val, n_feat, det_name)

                if X_test_m is None:
                    print(f"    [SKIP] {det_name} W={window_sec}: shape mismatch "
                          f"(model expects {n_feat})")
                    continue

                result = _evaluate_both_directions(detector, X_test_m, y_test, X_val_m)
                result["detector"] = det_name
                result["window_sec"] = window_sec
                rows.append(result)

                inv_tag = "✓ INVERTED" if result["inversion_confirmed"] else "  normal"
                print(
                    f"    {det_name:25s} W={window_sec:2d}  "
                    f"F1_norm={result['f1_normal']:.4f}  "
                    f"F1_inv={result['f1_inverted']:.4f}  "
                    f"Δ={result['f1_delta']:+.4f}  {inv_tag}"
                )
            except Exception as e:
                print(f"    [ERROR] {det_name} W={window_sec}: {e}")

    if not rows:
        print("\n  [ERROR] No models evaluated. Run training first.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  Saved: {RESULTS_CSV}")

    # ── Summary ──
    inv_count = df["inversion_confirmed"].sum()
    total = len(df)
    mean_delta = df["f1_delta"].mean()
    print(f"\n  Summary:")
    print(f"    {inv_count}/{total} models show score inversion (anomaly scored LOWER than normal)")
    print(f"    Mean F1 delta (inverted - normal): {mean_delta:+.4f}")

    # ── Figure ──
    _plot_inversion(df)

    print(f"\n{'='*70}")
    print("  Score inversion experiment complete.")
    print(f"{'='*70}\n")


def _plot_inversion(df: pd.DataFrame):
    """Bar chart comparing normal vs inverted F1 for each deep model."""
    detectors = df["detector"].unique()
    windows = sorted(df["window_sec"].unique())

    fig, axes = plt.subplots(1, len(detectors), figsize=(4.5 * len(detectors), 3.5),
                              sharey=True, squeeze=False)
    axes = axes[0]

    C_NORM = "#C62828"
    C_INV = "#1565C0"

    for ax, det in zip(axes, detectors):
        sub = df[df["detector"] == det].sort_values("window_sec")
        x = np.arange(len(sub))
        bw = 0.35
        ax.bar(x - bw/2, sub["f1_normal"], bw, color=C_NORM, label="Normal (high=anom)")
        ax.bar(x + bw/2, sub["f1_inverted"], bw, color=C_INV, label="Inverted (low=anom)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"W={w}" for w in sub["window_sec"]])
        ax.set_title(det.replace("_", "-"))
        ax.set_ylim(0, max(0.15, df[["f1_normal", "f1_inverted"]].max().max() + 0.02))
        ax.grid(axis="y", linestyle=":", alpha=0.4)

        # Annotate deltas
        for i, (_, row) in enumerate(sub.iterrows()):
            if row["f1_delta"] > 0.001:
                ax.annotate(f"+{row['f1_delta']:.3f}", (i + bw/2, row["f1_inverted"]),
                           fontsize=6, ha="center", va="bottom", color=C_INV)

    axes[0].set_ylabel("Window-level F1")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Deep Model Score Inversion: SKAB Plateau Faults", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = FIGURES_DIR / "fig_score_inversion.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Figure saved: {out}")


if __name__ == "__main__":
    main()
