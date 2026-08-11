#!/usr/bin/env python3
"""
Generate fig_window_sensitivity_skab.pdf and fig_window_sensitivity_metropt.pdf

Two-panel line plots: Track A (left), Track B (right).
Each line = one detector's F1_PAK across window sizes {5, 10, 30, 60}s.

Data source: results/tables/track_a_results.csv, track_b_results.csv
Output:      results/figures/fig_window_sensitivity_{skab,metropt}.{pdf,png}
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
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TRACK_A = ROOT / "results" / "tables" / "track_a_results.csv"
TRACK_B = ROOT / "results" / "tables" / "track_b_results.csv"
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
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

WINDOW_SIZES = [5, 10, 30, 60]

# Assign consistent colors + styles per detector tier
_CLASSICAL = {"linewidth": 1.6, "linestyle": "-", "markersize": 5}
_ONLINE    = {"linewidth": 1.6, "linestyle": "--", "markersize": 5, "markevery": 1}
_DEEP      = {"linewidth": 1.4, "linestyle": ":", "markersize": 5}
_ENSEMBLE  = {"linewidth": 1.8, "linestyle": "-.", "markersize": 6}

DETECTOR_STYLE = {
    "IF":      {"color": "#1565C0", "marker": "o", **_CLASSICAL},
    "LOF":     {"color": "#2E7D32", "marker": "s", **_CLASSICAL},
    "OCSVM":   {"color": "#E65100", "marker": "^", **_CLASSICAL},
    "ZScore":  {"color": "#6A1B9A", "marker": "D", **_CLASSICAL},
    "ECOD":    {"color": "#00897B", "marker": "o", **_CLASSICAL},
    "HST":     {"color": "#4E342E", "marker": "s", **_ONLINE},
    "RRCF":    {"color": "#37474F", "marker": "^", **_ONLINE},
    "LSTM_AE":           {"color": "#FFB300", "marker": "^", **_DEEP},
    "AnomalyTransformer":{"color": "#D32F2F", "marker": "^", **_DEEP},
    "TranAD":            {"color": "#AD1457", "marker": "^", **_DEEP},
    "Ensemble":          {"color": "#212121", "marker": "D", **_ENSEMBLE},
}
DET_LABELS = {
    "IF": "IF", "LOF": "LOF", "OCSVM": "OCSVM", "ZScore": "ZScore",
    "ECOD": "ECOD", "HST": "HST", "RRCF": "RRCF",
    "LSTM_AE": "LSTM-AE", "AnomalyTransformer": "AnomalyTransformer",
    "TranAD": "TranAD", "Ensemble": "Ensemble",
}

# Desired detector order (top performers first)
DETECTOR_ORDER = ["IF", "LOF", "OCSVM", "ZScore", "ECOD", "HST", "RRCF",
                  "LSTM_AE", "AnomalyTransformer", "TranAD", "Ensemble"]


def _load(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _plot_dataset(dataset: str, title: str):
    a = _load(TRACK_A)
    b = _load(TRACK_B)

    a_ds = a[a["dataset"] == dataset] if not a.empty else pd.DataFrame()
    b_ds = b[b["dataset"] == dataset] if not b.empty else pd.DataFrame()

    panels = [
        (a_ds, "Track A (native)"),
        (b_ds, "Track B (zero-shot)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(f"{title} — window-size sensitivity", fontsize=14,
                 fontweight="bold", y=0.98)

    x_idx = list(range(len(WINDOW_SIZES)))

    for ax, (df_panel, panel_title) in zip(axes, panels):
        if df_panel.empty:
            ax.set_title(panel_title)
            ax.text(0.5, 0.5, "No data", ha="center", transform=ax.transAxes)
            continue

        present = [d for d in DETECTOR_ORDER if d in df_panel["detector"].values]

        for det in present:
            sub = df_panel[df_panel["detector"] == det]
            ys = []
            for w in WINDOW_SIZES:
                row = sub[sub["window_sec"] == w]
                ys.append(float(row["f1_pak"].iloc[0]) if not row.empty else np.nan)

            style = DETECTOR_STYLE.get(det, {"color": "gray", "marker": "x",
                                              "linewidth": 1, "linestyle": "-",
                                              "markersize": 4})
            ax.plot(x_idx, ys, label=DET_LABELS.get(det, det), **style)

        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(w) for w in WINDOW_SIZES])
        ax.set_xlim(-0.25, len(WINDOW_SIZES) - 0.75)
        ax.set_xlabel("Window size (s)")
        ax.set_title(panel_title, fontsize=11)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.set_axisbelow(True)

    # Compute global ymax
    all_vals = []
    for df_panel, _ in panels:
        if not df_panel.empty and "f1_pak" in df_panel.columns:
            all_vals.extend(df_panel["f1_pak"].dropna().tolist())
    ymax = min(1.0, max(0.6, max(all_vals) + 0.05)) if all_vals else 0.6
    for ax in axes:
        ax.set_ylim(0, ymax)

    axes[0].set_ylabel(r"$F_1^{PA\%K}$", fontsize=12)

    # Shared legend below both panels
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in labels:
                handles.append(hi)
                labels.append(li)

    fig.legend(handles, labels, loc="lower center",
               ncol=min(6, len(handles)),
               frameon=True, framealpha=0.9, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, -0.02), fontsize=8.5)

    plt.subplots_adjust(bottom=0.18, wspace=0.05, top=0.88)

    return fig


def main():
    for ds, title in [("skab", "SKAB"), ("metropt", "MetroPT-3")]:
        fig = _plot_dataset(ds, title)
        for ext in ("pdf", "png"):
            out = OUT_DIR / f"fig_window_sensitivity_{ds}.{ext}"
            fig.savefig(out)
            print(f"  Saved: {out}")
        plt.close(fig)

    print("Done.")


if __name__ == "__main__":
    main()
