#!/usr/bin/env python3
"""
Generate fig_fault_timeline.pdf — Kafka KRaft fault injection results.

Left panel:  boxplot of cluster recovery time (log scale).
Right panel: bar chart of max delivery gap with CI error bars.

Data source: results/tables/fault_injection.csv
Output:      results/figures/fig_fault_timeline.{pdf,png}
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

CSV_PATH = ROOT / "results" / "tables" / "fault_injection.csv"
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

SCENARIOS = {
    "S1": {"label": "Follower kill", "color": "#1976D2"},
    "S2": {"label": "Controller kill", "color": "#388E3C"},
    "S3": {"label": "Net partition", "color": "#E65100"},
}


def main():
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found.")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip().lower() for c in df.columns]

    fig, (ax_box, ax_bar) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(r"Kafka KRaft fault injection ($N=20$ trials per scenario)",
                 fontsize=14, fontweight="bold", y=0.98)

    # --- Left panel: boxplot of recovery time (log scale) ---
    scenario_ids = list(SCENARIOS.keys())
    rec_col = None
    for candidate in ["recovery_s", "recovery_time_s", "mean_recovery_s"]:
        if candidate in df.columns:
            rec_col = candidate
            break

    if rec_col:
        box_data = []
        for sid in scenario_ids:
            vals = df[df["scenario"] == sid][rec_col].dropna().values
            box_data.append(vals)

        bp = ax_box.boxplot(box_data, patch_artist=True, widths=0.5)
        for i, (patch, sid) in enumerate(zip(bp["boxes"], scenario_ids)):
            patch.set_facecolor(SCENARIOS[sid]["color"])
            patch.set_alpha(0.7)
            # Annotate median
            med = np.median(box_data[i])
            ax_box.annotate(f"{med:.1f} s", xy=(i + 1.15, med),
                            fontsize=8, color="#333333")

        ax_box.set_yscale("log")
        ax_box.set_xticklabels([f"{sid}\n{SCENARIOS[sid]['label']}"
                                 for sid in scenario_ids], fontsize=9)
        ax_box.set_ylabel("Recovery time (s, log scale)")
        ax_box.set_title("Cluster recovery time", fontsize=11)
        ax_box.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax_box.set_axisbelow(True)
    else:
        ax_box.text(0.5, 0.5, f"No recovery column found.\nCols: {df.columns.tolist()}",
                    ha="center", va="center", transform=ax_box.transAxes, fontsize=8)

    # --- Right panel: max delivery gap with CI ---
    gap_col = None
    for candidate in ["max_gap_s", "max_delivery_gap_s", "gap_s"]:
        if candidate in df.columns:
            gap_col = candidate
            break

    if gap_col:
        means, stds = [], []
        for sid in scenario_ids:
            vals = df[df["scenario"] == sid][gap_col].dropna().values
            means.append(np.mean(vals) if len(vals) else 0)
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)

        x = np.arange(len(scenario_ids))
        colors = [SCENARIOS[sid]["color"] for sid in scenario_ids]
        bars = ax_bar.bar(x, means, yerr=stds, capsize=5,
                          color=colors, alpha=0.7, edgecolor="white", linewidth=0.5)

        for i, (m, sid) in enumerate(zip(means, scenario_ids)):
            ax_bar.annotate(f"{m:.1f} s", xy=(i, m + stds[i] + 0.2),
                            ha="center", fontsize=9, fontweight="bold")

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([f"{sid}\n{SCENARIOS[sid]['label']}"
                                 for sid in scenario_ids], fontsize=9)
        ax_bar.set_ylabel("Max delivery gap (s)")
        ax_bar.set_title("Data-flow disruption (lower = better)", fontsize=11)
        ax_bar.set_ylim(0, max(means) * 1.4 if means else 10)
        ax_bar.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
        ax_bar.set_axisbelow(True)
    else:
        ax_bar.text(0.5, 0.5, f"No gap column found.\nCols: {df.columns.tolist()}",
                    ha="center", va="center", transform=ax_bar.transAxes, fontsize=8)

    plt.subplots_adjust(wspace=0.25, top=0.88)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_fault_timeline.{ext}"
        fig.savefig(out)
        print(f"  Saved: {out}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
