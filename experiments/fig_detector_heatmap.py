#!/usr/bin/env python3
"""
Generate fig_detector_heatmap_skab.pdf and fig_detector_heatmap_metropt.pdf

3-panel heatmap: Track A | Track B | Track C.
Rows = detectors (sorted by Track A mean), columns = window sizes.
Cells annotated with F1_PAK values; missing data hatched.

Data source: results/tables/track_{a,b,c}_results.csv
Output:      results/figures/fig_detector_heatmap_{skab,metropt}.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TRACK_A = ROOT / "results" / "tables" / "track_a_results.csv"
TRACK_B = ROOT / "results" / "tables" / "track_b_results.csv"
TRACK_C = ROOT / "results" / "tables" / "track_c_results.csv"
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
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

WINDOW_SIZES = [5, 10, 30, 60]
DETECTOR_ORDER = ["ZScore", "LOF", "IF", "OCSVM", "Ensemble",
                   "ECOD", "AnomalyTransformer", "HST", "RRCF", "LSTM_AE", "TranAD"]
DET_LABELS = {
    "IF": "IF", "LOF": "LOF", "OCSVM": "OCSVM", "ZScore": "ZScore",
    "ECOD": "ECOD", "HST": "HST", "RRCF": "RRCF",
    "LSTM_AE": "LSTM-AE", "AnomalyTransformer": "AnomalyTransformer",
    "TranAD": "TranAD", "Ensemble": "Ensemble",
}


def _load(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _build_matrix(df: pd.DataFrame, dataset: str, detectors: list[str]):
    """Return (n_det x n_win) matrix, NaN where missing."""
    mat = np.full((len(detectors), len(WINDOW_SIZES)), np.nan)
    if df.empty:
        return mat
    sub = df[df["dataset"] == dataset]
    for i, det in enumerate(detectors):
        for j, w in enumerate(WINDOW_SIZES):
            row = sub[(sub["detector"] == det) & (sub["window_sec"] == w)]
            if not row.empty:
                mat[i, j] = float(row["f1_pak"].iloc[0])
    return mat


def _sort_detectors(a_df: pd.DataFrame, dataset: str) -> list[str]:
    """Sort detectors by mean Track A F1_PAK (descending)."""
    if a_df.empty:
        return DETECTOR_ORDER
    sub = a_df[a_df["dataset"] == dataset]
    if sub.empty:
        return DETECTOR_ORDER
    means = sub.groupby("detector")["f1_pak"].mean().sort_values(ascending=False)
    # Include all known detectors, even if not in data
    ordered = list(means.index)
    for d in DETECTOR_ORDER:
        if d not in ordered:
            ordered.append(d)
    return ordered


def _plot_dataset(dataset: str, title: str):
    a_df = _load(TRACK_A)
    b_df = _load(TRACK_B)
    c_df = _load(TRACK_C)

    detectors = _sort_detectors(a_df, dataset)

    panels = [
        (_build_matrix(a_df, dataset, detectors), "Track A (native)"),
        (_build_matrix(b_df, dataset, detectors), "Track B (zero-shot)"),
        (_build_matrix(c_df, dataset, detectors), "Track C (few-shot)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5),
                              gridspec_kw={"width_ratios": [1, 1, 1],
                                           "wspace": 0.15})
    fig.suptitle(f"{title} — detector performance across tracks",
                 fontsize=14, fontweight="bold", y=0.98)

    cmap = plt.cm.viridis

    for ax, (mat, panel_title) in zip(axes, panels):
        # Plot heatmap
        mask = np.isnan(mat)
        display = np.where(mask, 0, mat)

        im = ax.imshow(display, cmap=cmap, vmin=0, vmax=1, aspect="auto")

        # Hatched overlay for NaN cells
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if mask[i, j]:
                    rect = mpatches.FancyBboxPatch(
                        (j - 0.5, i - 0.5), 1, 1,
                        boxstyle="square,pad=0", linewidth=0,
                        facecolor="#e0e0e0", edgecolor="none")
                    ax.add_patch(rect)
                    ax.text(j, i, "n/a", ha="center", va="center",
                            fontsize=7.5, color="#999999", style="italic")
                else:
                    # Value annotation
                    val = mat[i, j]
                    text_color = "white" if val < 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, fontweight="bold", color=text_color)

        ax.set_xticks(range(len(WINDOW_SIZES)))
        ax.set_xticklabels([str(w) for w in WINDOW_SIZES])
        ax.set_xlabel("Window (s)")
        ax.set_title(panel_title, fontsize=11)

        if ax == axes[0]:
            ax.set_yticks(range(len(detectors)))
            ax.set_yticklabels([DET_LABELS.get(d, d) for d in detectors],
                               fontsize=9)
        else:
            ax.set_yticks(range(len(detectors)))
            ax.set_yticklabels([])

    # Colorbar — placed explicitly on the right side
    plt.subplots_adjust(top=0.90, bottom=0.08, right=0.85, left=0.12, wspace=0.15)
    cax = fig.add_axes([0.87, 0.15, 0.015, 0.65])  # [left, bottom, width, height]
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"$F_1^{PA\%K}$", fontsize=12, rotation=270, labelpad=20)

    return fig


def main():
    for ds, title in [("skab", "SKAB"), ("metropt", "MetroPT-3")]:
        fig = _plot_dataset(ds, title)
        for ext in ("pdf", "png"):
            out = OUT_DIR / f"fig_detector_heatmap_{ds}.{ext}"
            fig.savefig(out)
            print(f"  Saved: {out}")
        plt.close(fig)

    print("Done.")


if __name__ == "__main__":
    main()
