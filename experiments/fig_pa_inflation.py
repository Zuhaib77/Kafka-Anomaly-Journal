#!/usr/bin/env python3
"""
Generate fig_pa_inflation.pdf — PA vs PA%K metric inflation comparison.

Side-by-side panels for SKAB and MetroPT-3 at W=30s, showing how F1_PA
inflates scores relative to F1_PAK.

Data source: results/tables/track_a_results.csv
Output:      results/figures/fig_pa_inflation.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / "results" / "tables" / "track_a_results.csv"
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

DETECTOR_ORDER = ["IF", "LOF", "OCSVM", "ZScore", "ECOD", "HST", "RRCF",
                   "LSTM_AE", "AnomalyTransformer", "TranAD", "Ensemble"]
DET_LABELS = {
    "IF": "IF", "LOF": "LOF", "OCSVM": "OCSVM", "ZScore": "ZScore",
    "ECOD": "ECOD", "HST": "HST", "RRCF": "RRCF", "LSTM_AE": "LSTM-AE",
    "AnomalyTransformer": "Anomaly\nTransformer", "TranAD": "TranAD",
    "Ensemble": "Ensemble",
}
COLORS = {
    "pa":  "#EF9A9A",   # light red / salmon
    "pak": "#00897B",   # teal
}
W_SEC = 30


def main():
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found.")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip().lower() for c in df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(
        r"Point-adjust metric inflation: $F_1^{PA}$ vs strict $F_1^{PA\%K}$",
        fontsize=14, fontweight="bold", y=0.98,
    )

    for ax, ds, title in zip(axes,
                              ["skab", "metropt"],
                              [f"SKAB (Track A, $W=30$s)",
                               f"MetroPT-3 (Track A, $W=30$s)"]):
        sub = df[(df["dataset"] == ds) & (df["window_sec"] == W_SEC)]

        # Filter to detectors present
        present = [d for d in DETECTOR_ORDER if d in sub["detector"].values]
        if not present:
            ax.text(0.5, 0.5, "No data", ha="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        n = len(present)
        x = np.arange(n)
        bar_w = 0.35

        pa_vals = [float(sub[sub["detector"] == d]["f1_pa"].iloc[0])
                   for d in present]
        pak_vals = [float(sub[sub["detector"] == d]["f1_pak"].iloc[0])
                    for d in present]

        ax.bar(x - bar_w / 2, pa_vals, bar_w,
               color=COLORS["pa"], alpha=0.85,
               label=r"$F_1^{PA}$", edgecolor="white", linewidth=0.5)
        ax.bar(x + bar_w / 2, pak_vals, bar_w,
               color=COLORS["pak"], alpha=0.85,
               label=r"$F_1^{PA\%K}$", edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([DET_LABELS.get(d, d) for d in present],
                           rotation=45, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(r"$F_1$ score", fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               frameon=True, framealpha=0.9, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10)

    plt.subplots_adjust(bottom=0.34, wspace=0.05, top=0.88)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_pa_inflation.{ext}"
        fig.savefig(out)
        print(f"  Saved: {out}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
