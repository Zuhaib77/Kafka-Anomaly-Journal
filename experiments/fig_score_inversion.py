#!/usr/bin/env python3
"""
Generate fig_score_inversion.pdf — Deep model score inversion on SKAB.

Shows normal vs inverted F1 for each (detector, window) combination,
with delta annotations. Uses a tall 2-row layout for readability.

Data source: results/tables/score_inversion_results.csv
Output:      results/figures/fig_score_inversion.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / "results" / "tables" / "score_inversion_results.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

COLORS = {
    "normal":   "#D32F2F",   # red
    "inverted": "#1976D2",   # blue
}
WINDOW_SIZES = [5, 10, 30, 60]
DETECTORS = ["LSTM_AE", "AnomalyTransformer", "TranAD"]
DET_LABELS = {
    "LSTM_AE": "LSTM-AE",
    "AnomalyTransformer": "AnomalyTransformer",
    "TranAD": "TranAD",
}


def main():
    # --- Load data ----------------------------------------------------------
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found. Run score_inversion_experiment first.")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    required = {"detector", "window_sec", "f1_normal", "f1_inverted", "f1_delta",
                "inversion_confirmed"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: CSV missing columns: {missing}")
        sys.exit(1)

    # --- Create figure: 1 row x 3 columns, wider and taller ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharey=True)
    fig.suptitle("Deep Model Score Inversion: SKAB Plateau Faults",
                 fontsize=13, fontweight="bold", y=1.0)

    bar_width = 0.32
    x = np.arange(len(WINDOW_SIZES))

    for ax, det in zip(axes, DETECTORS):
        sub = df[df["detector"] == det].sort_values("window_sec")

        f1_norm = [float(sub[sub["window_sec"] == w]["f1_normal"].iloc[0])
                   if not sub[sub["window_sec"] == w].empty else 0
                   for w in WINDOW_SIZES]
        f1_inv = [float(sub[sub["window_sec"] == w]["f1_inverted"].iloc[0])
                  if not sub[sub["window_sec"] == w].empty else 0
                  for w in WINDOW_SIZES]
        deltas = [float(sub[sub["window_sec"] == w]["f1_delta"].iloc[0])
                  if not sub[sub["window_sec"] == w].empty else 0
                  for w in WINDOW_SIZES]
        confirmed = [bool(sub[sub["window_sec"] == w]["inversion_confirmed"].iloc[0])
                     if not sub[sub["window_sec"] == w].empty else False
                     for w in WINDOW_SIZES]

        bars_n = ax.bar(x - bar_width / 2, f1_norm, bar_width,
                        color=COLORS["normal"], alpha=0.85,
                        label="Normal (high=anom)", edgecolor="white", linewidth=0.5)
        bars_i = ax.bar(x + bar_width / 2, f1_inv, bar_width,
                        color=COLORS["inverted"], alpha=0.85,
                        label="Inverted (low=anom)", edgecolor="white", linewidth=0.5)

        # Delta annotations
        for i, (delta, conf) in enumerate(zip(deltas, confirmed)):
            max_h = max(f1_norm[i], f1_inv[i])
            marker = "INV" if conf else ""
            color = COLORS["inverted"] if conf else "#888888"
            label = f"+{delta:.3f}" if conf else f"+{delta:.3f}"
            ax.annotate(label,
                        xy=(x[i], max_h + 0.02),
                        ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold", color=color)

        ax.set_title(DET_LABELS[det], fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"W={w}" for w in WINDOW_SIZES])
        ax.set_ylim(0, 0.65)
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(r"Window-level $F_1$", fontsize=11)

    # Legend — single shared legend below
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               frameon=True, framealpha=0.9, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, -0.02), fontsize=9)

    plt.subplots_adjust(bottom=0.15, wspace=0.08, top=0.88)

    # --- Save ---------------------------------------------------------------
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_score_inversion.{ext}"
        fig.savefig(out)
        print(f"  Saved: {out}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
