#!/usr/bin/env python3
"""
Generate fig_track_c_normalisation.pdf — Track C score normalisation ablation.

Shows raw vs normalised F1_PAK for ALL 5 classical detectors on both datasets,
with delta annotations where improvement occurs.

Data source: results/tables/track_c_results.csv + track_c_normalised.csv
Output:      results/figures/fig_track_c_normalisation.{pdf,png}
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

RAW_CSV = ROOT / "results" / "tables" / "track_c_results.csv"
NORM_CSV = ROOT / "results" / "tables" / "track_c_normalised.csv"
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

DETECTORS = ["IF", "LOF", "OCSVM", "ZScore", "ECOD"]
DET_LABELS = {"IF": "IF", "LOF": "LOF", "OCSVM": "OCSVM",
              "ZScore": "ZScore", "ECOD": "ECOD"}
DATASETS = ["skab", "metropt"]
DS_LABELS = {"skab": "SKAB", "metropt": "MetroPT-3"}
COLORS = {"raw": "#D32F2F", "norm": "#1976D2"}


def _load_mean_pak(csv_path: Path, dataset: str, pak_col: str = "f1_pak") -> dict[str, float]:
    """Load CSV and return {detector: mean f1_pak across windows} for dataset."""
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Find the right column
    col = None
    for candidate in [pak_col, "f1_pak", "f1pak", "f1_pa%k", "f1_pa_k"]:
        if candidate in df.columns:
            col = candidate
            break
    if col is None:
        print(f"  WARNING: {csv_path} has no PAK column. Columns: {df.columns.tolist()}")
        return {}

    sub = df[df["dataset"] == dataset]
    if sub.empty:
        return {}

    return sub.groupby("detector")[col].mean().to_dict()


def main():
    # --- Load data ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.suptitle(r"Track C: Score Normalisation Effect on $F_1^{PA\%K}$",
                 fontsize=13, fontweight="bold", y=0.98)

    bar_width = 0.32
    x = np.arange(len(DETECTORS))

    for ax, ds in zip(axes, DATASETS):
        raw_vals = _load_mean_pak(RAW_CSV, ds, "f1_pak")
        norm_vals = _load_mean_pak(NORM_CSV, ds, "f1pak_norm")

        raw_y = [raw_vals.get(d, 0.0) for d in DETECTORS]
        norm_y = [norm_vals.get(d, 0.0) for d in DETECTORS]

        bars_r = ax.bar(x - bar_width / 2, raw_y, bar_width,
                        color=COLORS["raw"], alpha=0.85,
                        label="Raw Track C", edgecolor="white", linewidth=0.5)
        bars_n = ax.bar(x + bar_width / 2, norm_y, bar_width,
                        color=COLORS["norm"], alpha=0.85,
                        label="Normalised Track C", edgecolor="white", linewidth=0.5)

        # Delta annotations where improvement > 0.02
        for i, (r, n) in enumerate(zip(raw_y, norm_y)):
            delta = n - r
            if abs(delta) > 0.02:
                max_h = max(r, n)
                color = "#1976D2" if delta > 0 else "#D32F2F"
                sign = "+" if delta > 0 else ""
                ax.annotate(f"{sign}{delta:.3f}",
                            xy=(x[i], max_h + 0.02),
                            ha="center", va="bottom",
                            fontsize=8, fontweight="bold", color=color)

        ax.set_title(DS_LABELS[ds], fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([DET_LABELS[d] for d in DETECTORS], rotation=0)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(r"Mean $F_1^{PA\%K}$ (across windows)", fontsize=11)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               frameon=True, framealpha=0.9, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, -0.02), fontsize=9)

    plt.subplots_adjust(bottom=0.15, wspace=0.08, top=0.88)

    # --- Save ---------------------------------------------------------------
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_track_c_normalisation.{ext}"
        fig.savefig(out)
        print(f"  Saved: {out}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
