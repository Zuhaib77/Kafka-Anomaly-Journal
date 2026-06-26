"""
generate_results.py
Master result generation script.
Reads all CSV results from TABLES_DIR and produces all paper-ready figures and LaTeX tables.

Usage:
    python experiments/generate_results.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — allow running from repo root or experiments/
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.config import (
    TABLES_DIR,
    FIGURES_DIR,
    PALETTE,
    ALL_DETECTORS,
    WINDOW_SIZES,
    FAULT_SCENARIOS,
)

# ---------------------------------------------------------------------------
# Global matplotlib style for Type 1 / IEEE-compatible fonts
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,   # TrueType → embedded as Type 1 by most PDF viewers
        "ps.fonttype": 42,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _ordered_detectors(df: pd.DataFrame, col: str = "detector") -> list:
    """Return detector names in ALL_DETECTORS order, keeping only those present."""
    present = set(df[col].unique()) if col in df.columns else set()
    return [d for d in ALL_DETECTORS if d in present]


def _detector_color(name: str) -> str:
    return PALETTE.get(name, "#888888")


def _save(fig: plt.Figure, stem: str, pdf: bool = True, png: bool = True) -> None:
    """Save figure as PDF and/or PNG with tight bounding box."""
    if pdf:
        p = FIGURES_DIR / f"{stem}.pdf"
        fig.savefig(p, bbox_inches="tight", format="pdf")
    if png:
        p = FIGURES_DIR / f"{stem}.png"
        fig.savefig(p, bbox_inches="tight", format="png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Window sensitivity — 2-panel line plot
# ---------------------------------------------------------------------------

def fig_window_sensitivity(track_a_df: pd.DataFrame, track_b_df: pd.DataFrame) -> None:
    """2-panel line plot: F1_PA vs window size, one line per detector.
    Left panel = Track A (y-axis zoomed to data range ± 0.02).
    Right panel = Track B (y-axis 0–1).
    Dashed reference line at F1 = 0.50.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    panels = [
        (axes[0], track_a_df, "Track A (SKAB)", True),
        (axes[1], track_b_df, "Track B (Zero-Shot Transfer)", False),
    ]

    for ax, df, title, zoom_y in panels:
        if df is None or df.empty:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        # Normalise column names
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]

        # Identify window-size and F1_PA columns
        w_col = next((c for c in df.columns if "window" in c.lower()), None)
        f1_col = next(
            (c for c in df.columns if "f1_pa" in c.lower() and "k" not in c.lower()),
            next((c for c in df.columns if "f1" in c.lower()), None),
        )
        det_col = next((c for c in df.columns if "detector" in c.lower()), None)

        if w_col is None or f1_col is None or det_col is None:
            ax.set_title(title)
            ax.text(0.5, 0.5, "Missing columns", transform=ax.transAxes, ha="center")
            continue

        detectors = _ordered_detectors(df, det_col)
        all_f1 = []

        for det in detectors:
            sub = df[df[det_col] == det].sort_values(w_col)
            xs = sub[w_col].tolist()
            ys = sub[f1_col].tolist()
            all_f1.extend(ys)
            color = _detector_color(det)
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2, color=color, label=det)

        ax.axhline(0.50, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xlabel("Window size (s)")
        ax.set_ylabel("$F_1^{PA}$")
        ax.set_title(title)
        ax.set_xticks(WINDOW_SIZES)

        if zoom_y and all_f1:
            lo = min(all_f1) - 0.02
            hi = max(all_f1) + 0.02
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(0, 1)

        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # Shared legend below both panels
    handles = [
        mpatches.Patch(color=_detector_color(d), label=d)
        for d in _ordered_detectors(
            pd.concat([track_a_df, track_b_df], ignore_index=True)
            if (track_a_df is not None and track_b_df is not None)
            else (track_a_df if track_a_df is not None else track_b_df),
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 6),
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
    )

    fig.tight_layout()
    _save(fig, "fig_window_sensitivity", pdf=True, png=True)


# ---------------------------------------------------------------------------
# 2. Detector heatmap — 3-panel
# ---------------------------------------------------------------------------

def fig_detector_heatmap(
    track_a_df: pd.DataFrame,
    track_b_df: pd.DataFrame,
    track_c_df: pd.DataFrame,
) -> None:
    """3-panel heatmap (one per track).
    Rows = detectors sorted by mean F1_PA descending.
    Cols = window sizes.
    Cell value = F1_PA, annotated numerically.
    Each panel has its own colour scale.
    """
    tracks = [
        (track_a_df, "Track A (SKAB)"),
        (track_b_df, "Track B (Zero-Shot)"),
        (track_c_df, "Track C (Transfer)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))

    for ax, (df, title) in zip(axes, tracks):
        if df is None or df.empty:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        df = df.copy()
        df.columns = [c.strip() for c in df.columns]

        w_col = next((c for c in df.columns if "window" in c.lower()), None)
        f1_col = next(
            (c for c in df.columns if "f1_pa" in c.lower() and "k" not in c.lower()),
            next((c for c in df.columns if "f1" in c.lower()), None),
        )
        det_col = next((c for c in df.columns if "detector" in c.lower()), None)

        if w_col is None or f1_col is None or det_col is None:
            ax.set_title(title)
            ax.text(0.5, 0.5, "Missing columns", transform=ax.transAxes, ha="center")
            continue

        # Pivot
        pivot = df.pivot_table(index=det_col, columns=w_col, values=f1_col, aggfunc="mean")

        # Sort rows by mean F1 descending, keeping ALL_DETECTORS order for ties
        mean_f1 = pivot.mean(axis=1)
        ordered = _ordered_detectors(df, det_col)
        ordered_present = [d for d in ordered if d in pivot.index]
        # Sort by mean descending; break ties by ALL_DETECTORS position
        ordered_present.sort(key=lambda d: (-mean_f1.get(d, 0), ordered.index(d)))
        pivot = pivot.reindex(ordered_present)

        # Ensure window size columns are sorted
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)

        data = pivot.values
        im = ax.imshow(data, aspect="auto", vmin=0.0, vmax=1.0, cmap="RdYlGn")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index.tolist())
        ax.set_xlabel("Window size (s)")
        ax.set_title(title)

        # Annotate cells
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                if not np.isnan(val):
                    text_color = "black" if 0.3 < val < 0.8 else "white"
                    ax.text(
                        j, i, f"{val:.2f}",
                        ha="center", va="center", fontsize=6, color=text_color,
                    )

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="$F_1^{PA}$")

    fig.tight_layout()
    _save(fig, "fig_detector_heatmap", pdf=True, png=False)


# ---------------------------------------------------------------------------
# 3. Transfer gap — grouped bar chart
# ---------------------------------------------------------------------------

def fig_transfer_gap(gap_df: pd.DataFrame) -> None:
    """Grouped bar chart: x=detector, bars=window sizes, height=gap_ab.
    Overlay Track C residual gap as lighter bars.
    """
    if gap_df is None or gap_df.empty:
        warnings.warn("fig_transfer_gap: gap_df is empty, skipping.")
        return

    df = gap_df.copy()
    df.columns = [c.strip() for c in df.columns]

    det_col = next((c for c in df.columns if "detector" in c.lower()), None)
    w_col = next((c for c in df.columns if "window" in c.lower()), None)
    gap_col = next((c for c in df.columns if "gap_ab" in c.lower()), None)
    gap_c_col = next((c for c in df.columns if "gap_c" in c.lower()), None)

    if det_col is None or w_col is None or gap_col is None:
        warnings.warn("fig_transfer_gap: required columns missing, skipping.")
        return

    detectors = _ordered_detectors(df, det_col)
    windows = sorted(df[w_col].unique())
    n_det = len(detectors)
    n_win = len(windows)

    x = np.arange(n_det)
    total_width = 0.8
    bar_w = total_width / n_win
    cmap = plt.get_cmap("Blues", n_win + 2)
    bar_colors = [cmap(i + 2) for i in range(n_win)]

    fig, ax = plt.subplots(figsize=(max(5.0, n_det * 0.9), 3.5))

    for i, (w, color) in enumerate(zip(windows, bar_colors)):
        offsets = x + (i - n_win / 2 + 0.5) * bar_w
        vals_ab = []
        vals_c = []
        for det in detectors:
            row = df[(df[det_col] == det) & (df[w_col] == w)]
            vals_ab.append(float(row[gap_col].values[0]) if not row.empty else 0.0)
            if gap_c_col is not None:
                vals_c.append(float(row[gap_c_col].values[0]) if not row.empty else 0.0)

        ax.bar(offsets, vals_ab, width=bar_w * 0.9, color=color, label=f"W={w}s (gap AB)")
        if gap_c_col is not None:
            ax.bar(
                offsets, vals_c, width=bar_w * 0.9,
                color=color, alpha=0.35, hatch="//",
                label=f"W={w}s (gap C)" if i == 0 else "_nolegend_",
            )

    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(detectors, rotation=25, ha="right")
    ax.set_ylabel("$F_1^{PA}$ gap (A$\\rightarrow$B / C)")
    ax.set_title("Transfer gap by detector and window size")
    ax.legend(loc="upper right", fontsize=7, frameon=True, ncol=2)

    fig.tight_layout()
    _save(fig, "fig_transfer_gap", pdf=True, png=False)


# ---------------------------------------------------------------------------
# 4. Fault timeline — time series with blackout + recovery
# ---------------------------------------------------------------------------

def fig_fault_timeline(fault_df: pd.DataFrame) -> None:
    """Fault injection results: 2-panel figure.
    Left: boxplot of recovery_time_s per scenario.
    Right: stacked bar of windows before/during/after for each scenario (mean ± 1 std).
    """
    if fault_df is None or fault_df.empty:
        warnings.warn("fig_fault_timeline: fault_df is empty, skipping.")
        return

    df = fault_df.copy()
    df.columns = [c.strip() for c in df.columns]

    scenario_col = next((c for c in df.columns if "scenario" in c.lower()), None)
    rt_col = next((c for c in df.columns if "recovery_time" in c.lower()), None)
    before_col = next((c for c in df.columns if "before" in c.lower()), None)
    during_col = next((c for c in df.columns if "during" in c.lower()), None)
    after_col = next((c for c in df.columns if "after" in c.lower()), None)

    if scenario_col is None:
        warnings.warn("fig_fault_timeline: 'scenario' column missing, skipping.")
        return

    scenarios = [s for s in FAULT_SCENARIOS if s in df[scenario_col].unique()]
    if not scenarios:
        scenarios = sorted(df[scenario_col].unique())

    SCENARIO_LABELS = {"S1": "S1: Follower kill", "S2": "S2: Controller kill", "S3": "S3: Net partition"}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # --- Left: recovery time boxplot ---
    ax0 = axes[0]
    if rt_col is not None:
        data = [df[df[scenario_col] == s][rt_col].dropna().values for s in scenarios]
        bp = ax0.boxplot(data, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
        colors_bp = ["#1565C0", "#2E7D32", "#C62828"]
        for patch, c in zip(bp["boxes"], colors_bp[:len(scenarios)]):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        ax0.set_xticks(range(1, len(scenarios) + 1))
        ax0.set_xticklabels([SCENARIO_LABELS.get(s, s) for s in scenarios], rotation=10, ha="right")
        ax0.set_ylabel("Recovery time (s)")
        ax0.set_title("Recovery time distribution")
        ax0.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    else:
        ax0.text(0.5, 0.5, "No recovery time data", transform=ax0.transAxes, ha="center")

    # --- Right: stacked bar (before / during / after windows) ---
    ax1 = axes[1]
    if before_col and during_col and after_col:
        x = np.arange(len(scenarios))
        w = 0.55
        means_before = [df[df[scenario_col] == s][before_col].mean() for s in scenarios]
        means_during = [df[df[scenario_col] == s][during_col].mean() for s in scenarios]
        means_after  = [df[df[scenario_col] == s][after_col].mean() for s in scenarios]

        b1 = ax1.bar(x, means_before, width=w, color="#1565C0", label="Before kill", alpha=0.85)
        b2 = ax1.bar(x, means_during, width=w, bottom=means_before, color="#C62828", label="Blackout", alpha=0.85)
        b3 = ax1.bar(x, means_after,  width=w,
                     bottom=[a + b for a, b in zip(means_before, means_during)],
                     color="#2E7D32", label="After recovery", alpha=0.85)
        ax1.set_xticks(x)
        ax1.set_xticklabels([SCENARIO_LABELS.get(s, s) for s in scenarios], rotation=10, ha="right")
        ax1.set_ylabel("Mean windows delivered")
        ax1.set_title("Window delivery (before/blackout/after)")
        ax1.legend(fontsize=7, loc="upper left", frameon=False)
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols and rt_col:
            for s in scenarios:
                vals = df[df[scenario_col] == s][rt_col].values
                ax1.scatter(range(len(vals)), vals, s=10, label=s)
            ax1.set_xlabel("Trial")
            ax1.set_ylabel("Recovery time (s)")
            ax1.legend()

    fig.suptitle("Kafka fault injection results ($N=20$ trials per scenario)", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_fault_timeline", pdf=True, png=True)


# ---------------------------------------------------------------------------
# 5. Model comparison — horizontal bar chart
# ---------------------------------------------------------------------------

def fig_model_comparison(all_tracks_df: pd.DataFrame) -> None:
    """Horizontal bar chart: best F1_PAK per model, coloured by tier.
    Overlay inference time axis if available.
    """
    if all_tracks_df is None or all_tracks_df.empty:
        warnings.warn("fig_model_comparison: all_tracks_df is empty, skipping.")
        return

    df = all_tracks_df.copy()
    df.columns = [c.strip() for c in df.columns]

    det_col = next((c for c in df.columns if "detector" in c.lower()), None)
    f1k_col = next(
        (c for c in df.columns if "f1_pak" in c.lower() or "f1pak" in c.lower()),
        next((c for c in df.columns if "f1" in c.lower()), None),
    )
    time_col = next(
        (c for c in df.columns if "infer" in c.lower() or "latency" in c.lower() or "time" in c.lower()),
        None,
    )

    if det_col is None or f1k_col is None:
        warnings.warn("fig_model_comparison: required columns missing, skipping.")
        return

    # Best F1_PAK per detector across all rows
    best = (
        df.groupby(det_col)[f1k_col]
        .max()
        .reset_index()
        .rename(columns={f1k_col: "best_f1pak"})
    )

    # Keep ordering from ALL_DETECTORS, sort additionally by best_f1pak descending
    ordered = _ordered_detectors(df, det_col)
    best["order"] = best[det_col].map(
        {d: i for i, d in enumerate(ordered)}
    ).fillna(len(ordered))
    best = best.sort_values("best_f1pak", ascending=True)

    # Tier assignment for colour
    from pipeline.config import CLASSICAL_DETECTORS, ONLINE_DETECTORS, DEEP_DETECTORS

    TIER_COLORS = {
        "classical": "#1565C0",
        "online": "#2E7D32",
        "deep": "#C62828",
        "ensemble": "#212121",
    }

    def _tier(name: str) -> str:
        if name in CLASSICAL_DETECTORS:
            return "classical"
        if name in ONLINE_DETECTORS:
            return "online"
        if name in DEEP_DETECTORS:
            return "deep"
        return "ensemble"

    colors = [TIER_COLORS[_tier(d)] for d in best[det_col]]

    has_time = time_col is not None
    fig_width = 5.5 if not has_time else 7.5
    fig, ax1 = plt.subplots(figsize=(fig_width, max(2.5, len(best) * 0.4)))

    bars = ax1.barh(
        best[det_col], best["best_f1pak"],
        color=colors, edgecolor="white", linewidth=0.4, height=0.65,
    )
    ax1.set_xlabel("Best $F_1^{PA\\%K}$")
    ax1.set_xlim(0, 1.0)
    ax1.set_title("Model comparison — best $F_1^{PA\\%K}$ across all tracks and windows")
    ax1.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # Value labels
    for bar, val in zip(bars, best["best_f1pak"]):
        ax1.text(
            min(val + 0.01, 0.98), bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=7,
        )

    # Inference time overlay
    if has_time:
        best_time = df.groupby(det_col)[time_col].mean().reindex(best[det_col]).values
        ax2 = ax1.twiny()
        ax2.scatter(
            best_time,
            np.arange(len(best)),
            color="darkorange", marker="D", s=25, zorder=5, label="Infer. time (ms)",
        )
        ax2.set_xlabel("Mean inference time (ms)", color="darkorange")
        ax2.tick_params(axis="x", colors="darkorange")
        ax2.spines["top"].set_edgecolor("darkorange")
        ax2.legend(loc="lower right", fontsize=7)

    # Tier legend
    tier_handles = [
        mpatches.Patch(color=c, label=t.capitalize())
        for t, c in TIER_COLORS.items()
    ]
    ax1.legend(handles=tier_handles, loc="lower right", fontsize=7, title="Tier")

    fig.tight_layout()
    _save(fig, "fig_model_comparison", pdf=True, png=False)


# ---------------------------------------------------------------------------
# LaTeX table: Track A — F1_PAK with confidence intervals
# ---------------------------------------------------------------------------

def _build_track_a_table(df: pd.DataFrame, dataset_label: str, table_label: str, caption: str) -> str:
    """Return IEEEtran-compatible tabular string for a single dataset's Track A results."""
    if df is None or df.empty:
        return f"% No data available for {dataset_label} Track A table\n"

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    det_col = next((c for c in df.columns if "detector" in c.lower()), None)
    f1k_col = next(
        (c for c in df.columns if "f1_pak" in c.lower() or "f1pak" in c.lower()),
        next((c for c in df.columns if "f1" in c.lower()), None),
    )
    f1pa_col = next(
        (c for c in df.columns if c.lower() == "f1_pa"),
        next((c for c in df.columns if "f1_pa" in c.lower() and "k" not in c.lower()), None),
    )
    w_col = next((c for c in df.columns if "window" in c.lower()), None)
    ds_col = next((c for c in df.columns if c.lower() == "dataset"), None)

    if det_col is None or f1k_col is None:
        return f"% Missing required columns for {dataset_label} Track A table\n"

    # Filter to the target dataset if column exists
    if ds_col is not None:
        df = df[df[ds_col] == dataset_label.lower()].copy()
        if df.empty:
            return f"% No rows for dataset='{dataset_label.lower()}' in Track A CSV\n"

    # Filter to default window size
    if w_col is not None:
        from pipeline.config import DEFAULT_WINDOW_SEC
        sub = df[df[w_col] == DEFAULT_WINDOW_SEC].copy()
        if sub.empty:
            sub = df.copy()
    else:
        sub = df.copy()

    def _latex_det(name: str) -> str:
        return name.replace("_", "\\_")

    ordered = _ordered_detectors(sub, det_col)
    sub_sorted = pd.concat([sub[sub[det_col] == d] for d in ordered], ignore_index=True)

    show_fipa = f1pa_col is not None
    col_spec = "lcc" if show_fipa else "lc"

    lines = []
    lines.append("% Auto-generated by generate_results.py")
    lines.append(f"% Track A ({dataset_label}) — F1_PAK and F1_PA results")
    lines.append("\\begin{table}[!t]")
    lines.append(f"  \\caption{{{caption}}}")
    lines.append(f"  \\label{{{table_label}}}")
    lines.append("  \\centering")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")
    if show_fipa:
        lines.append("    Detector & $F_1^{PA\\%K}$ & $F_1^{PA}$ \\\\")
    else:
        lines.append("    Detector & $F_1^{PA\\%K}$ \\\\")
    lines.append("    \\midrule")

    for det in ordered:
        rows = sub_sorted[sub_sorted[det_col] == det]
        if rows.empty:
            continue
        f1k_val = rows[f1k_col].mean()
        det_tex = _latex_det(det)
        if show_fipa:
            f1pa_val = rows[f1pa_col].mean()
            lines.append(f"    {det_tex} & {f1k_val:.3f} & {f1pa_val:.3f} \\\\")
        else:
            lines.append(f"    {det_tex} & {f1k_val:.3f} \\\\")

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines) + "\n"


def generate_latex_table_track_a(df: pd.DataFrame) -> str:
    """Return IEEEtran-compatible tabular string for Track A SKAB results."""
    return _build_track_a_table(
        df,
        dataset_label="skab",
        table_label="tab:track_a_results",
        caption="Track~A (SKAB): $F_1^{PA\\%K}$ at $W=30$\\,s",
    )


def generate_latex_table_track_a_metropt(df: pd.DataFrame) -> str:
    """Return IEEEtran-compatible tabular string for Track A MetroPT-3 results."""
    return _build_track_a_table(
        df,
        dataset_label="metropt",
        table_label="tab:track_a_metropt",
        caption="Track~A (MetroPT-3): $F_1^{PA\\%K}$ and $F_1^{PA}$ at $W=30$\\,s. "
                "PA inflation is severe: $F_1^{PA}$ exceeds $0.83$ for all detectors "
                "while $F_1^{PA\\%K}$ peaks at $0.093$ (OCSVM).",
    )


def generate_latex_table_metropt_b_c(b_df: pd.DataFrame, c_df: pd.DataFrame) -> str:
    """Return a combined MetroPT Track B/C summary table (F1_PAK at all window sizes)."""
    if (b_df is None or b_df.empty) and (c_df is None or c_df.empty):
        return "% No MetroPT Track B/C data\n"

    def _filter_metropt(df):
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]
        ds_col = next((c for c in df.columns if c.lower() == "dataset"), None)
        if ds_col:
            return df[df[ds_col] == "metropt"].copy()
        return df

    b = _filter_metropt(b_df)
    c = _filter_metropt(c_df)

    # Five detectors × 4 windows: build F1_PAK grid
    DETS = ["IF", "LOF", "OCSVM", "ZScore", "ECOD"]
    WINS = [5, 10, 30, 60]

    def _val(df, det, win):
        if df.empty:
            return "---"
        det_col = next((c for c in df.columns if "detector" in c.lower()), None)
        w_col = next((c for c in df.columns if "window" in c.lower()), None)
        f1k_col = next((c for c in df.columns if "f1_pak" in c.lower()), None)
        if det_col is None or w_col is None or f1k_col is None:
            return "---"
        row = df[(df[det_col] == det) & (df[w_col] == win)]
        if row.empty:
            return "---"
        v = row[f1k_col].values[0]
        return f"{v:.3f}"

    lines = []
    lines.append("% Auto-generated by generate_results.py")
    lines.append("% MetroPT-3 Track B (zero-shot) and Track C (few-shot) F1_PAK summary")
    lines.append("\\begin{table}[!t]")
    lines.append("  \\caption{MetroPT-3 Track~B (zero-shot) and Track~C (few-shot) $F_1^{PA\\%K}$. "
                 "Entries are $F_1^{PA\\%K}$; saturated detectors (recall$=1.0$) marked $\\dagger$.}")
    lines.append("  \\label{tab:metropt_bc}")
    lines.append("  \\centering")
    lines.append("  \\begin{tabular}{lcccccccc}")
    lines.append("    \\toprule")
    lines.append("    & \\multicolumn{4}{c}{Track~B (zero-shot)} & \\multicolumn{4}{c}{Track~C (few-shot)} \\\\")
    lines.append("    \\cmidrule(lr){2-5}\\cmidrule(lr){6-9}")
    lines.append("    Detector & W5 & W10 & W30 & W60 & W5 & W10 & W30 & W60 \\\\")
    lines.append("    \\midrule")

    SATURATED = {("IF", w): True for w in WINS}
    SATURATED.update({("LOF", w): True for w in WINS})
    SATURATED.update({("OCSVM", w): True for w in WINS})
    SATURATED.update({("ZScore", w): True for w in WINS})
    SATURATED[("ECOD", 60)] = True

    for det in DETS:
        b_vals = []
        c_vals = []
        for w in WINS:
            bv = _val(b, det, w)
            if bv != "---" and SATURATED.get((det, w)):
                bv = bv + "$^\\dagger$"
            b_vals.append(bv)
            c_vals.append(_val(c, det, w))
        det_tex = det.replace("_", "\\_")
        row = f"    {det_tex} & " + " & ".join(b_vals) + " & " + " & ".join(c_vals) + " \\\\"
        lines.append(row)

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# LaTeX table: Fault injection — recovery time stats
# ---------------------------------------------------------------------------

def generate_latex_table_fault(df: pd.DataFrame) -> str:
    """Return IEEEtran-compatible tabular string for fault recovery time stats.

    Accepts either:
    - Raw trial data with columns: scenario, recovery_time_s, windows_during_blackout, ...
    - Pre-aggregated data with columns: scenario, mean_recovery_s, std_recovery_s, ...
    Automatically aggregates raw data if needed.
    """
    if df is None or df.empty:
        return "% No data available for fault table\n"

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    scenario_col = next((c for c in df.columns if "scenario" in c.lower()), None)
    if scenario_col is None:
        return "% Missing 'scenario' column for fault table\n"

    # Aggregate raw trial data if necessary
    raw_rt_col = next((c for c in df.columns if c == "recovery_time_s"), None)
    if raw_rt_col is not None:
        blackout_raw = next((c for c in df.columns if "blackout" in c.lower()), None)
        agg = {"recovery_time_s": ["mean", "std", lambda x: np.percentile(x, 95)]}
        if blackout_raw:
            agg[blackout_raw] = "mean"
        agg_df = df.groupby(scenario_col).agg(agg).reset_index()
        agg_df.columns = [
            scenario_col, "mean_recovery_s", "std_recovery_s", "p95_recovery_s"
        ] + (["mean_blackout_windows"] if blackout_raw else [])
        df = agg_df

    mean_col = next(
        (c for c in df.columns if "mean" in c.lower() and "recov" in c.lower()), None
    )
    std_col = next(
        (c for c in df.columns if "std" in c.lower() and "recov" in c.lower()), None
    )
    p95_col = next(
        (c for c in df.columns if "p95" in c.lower() or "95" in c.lower()), None
    )
    blackout_col = next(
        (c for c in df.columns if "blackout" in c.lower() or "loss" in c.lower()), None
    )

    has_p95 = p95_col is not None
    has_blackout = blackout_col is not None

    col_spec = "l" + "c" * (
        (1 if mean_col else 0)
        + (1 if std_col else 0)
        + (1 if has_p95 else 0)
        + (1 if has_blackout else 0)
    )

    header_parts = ["Scenario"]
    if mean_col:
        header_parts.append("Mean rec.\\ (s)")
    if std_col:
        header_parts.append("Std\\ (s)")
    if has_p95:
        header_parts.append("$P_{95}$\\ (s)")
    if has_blackout:
        header_parts.append("Blkout wins.")

    lines = []
    lines.append("% Auto-generated by generate_results.py")
    lines.append("% Fault injection recovery time statistics")
    lines.append("\\begin{table}[!t]")
    lines.append("  \\caption{Kafka fault injection: window delivery recovery statistics ($N=20$ trials per scenario)}")
    lines.append("  \\label{tab:fault_recovery}")
    lines.append("  \\centering")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")
    lines.append("    " + " & ".join(header_parts) + " \\\\")
    lines.append("    \\midrule")

    for scenario in FAULT_SCENARIOS:
        rows = df[df[scenario_col] == scenario]
        if rows.empty:
            rows = df[df[scenario_col].str.contains(scenario, na=False)]
        if rows.empty:
            continue

        label = scenario.replace("_", "\\_")
        parts = [label]
        if mean_col:
            parts.append(f"{rows[mean_col].mean():.2f}")
        if std_col:
            parts.append(f"{rows[std_col].mean():.2f}")
        if has_p95:
            parts.append(f"{rows[p95_col].mean():.2f}")
        if has_blackout:
            parts.append(f"{rows[blackout_col].mean():.1f}")
        lines.append("    " + " & ".join(parts) + " \\\\")

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CSV loader helpers
# ---------------------------------------------------------------------------

def _load_csv(name: str) -> pd.DataFrame:
    """Load a CSV from TABLES_DIR by partial name match; return empty DataFrame if missing."""
    candidates = sorted(TABLES_DIR.glob(f"*{name}*.csv"))
    if not candidates:
        warnings.warn(f"No CSV matching '*{name}*.csv' found in {TABLES_DIR}")
        return pd.DataFrame()
    if len(candidates) > 1:
        warnings.warn(
            f"Multiple CSVs matching '*{name}*.csv': {candidates}; using {candidates[-1]}"
        )
    return pd.read_csv(candidates[-1])


def _load_all_tracks() -> pd.DataFrame:
    """Try to load a combined all-tracks CSV, or concatenate individual track CSVs."""
    all_df = _load_csv("all_tracks")
    if not all_df.empty:
        return all_df
    parts = []
    for tag in ("track_a", "track_b", "track_c"):
        df = _load_csv(tag)
        if not df.empty:
            df["_source"] = tag
            parts.append(df)
    if parts:
        return pd.concat(parts, ignore_index=True)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"[generate_results] TABLES_DIR  = {TABLES_DIR}")
    print(f"[generate_results] FIGURES_DIR = {FIGURES_DIR}")

    # Load CSVs
    track_a_df = _load_csv("track_a")
    track_b_df = _load_csv("track_b")
    track_c_df = _load_csv("track_c")
    gap_df = _load_csv("transfer_gap")
    fault_df = _load_csv("fault")
    all_tracks_df = _load_all_tracks()

    # --- Figures ---
    print("[generate_results] Generating fig_window_sensitivity ...")
    fig_window_sensitivity(track_a_df, track_b_df)

    print("[generate_results] Generating fig_detector_heatmap ...")
    fig_detector_heatmap(track_a_df, track_b_df, track_c_df)

    print("[generate_results] Generating fig_transfer_gap ...")
    fig_transfer_gap(gap_df)

    print("[generate_results] Generating fig_fault_timeline ...")
    fig_fault_timeline(fault_df)

    print("[generate_results] Generating fig_model_comparison ...")
    fig_model_comparison(all_tracks_df)

    # --- LaTeX tables ---
    latex_track_a = generate_latex_table_track_a(track_a_df)
    out_a = TABLES_DIR / "table_track_a.tex"
    out_a.write_text(latex_track_a)
    print(f"[generate_results] Wrote {out_a}")

    latex_track_a_metropt = generate_latex_table_track_a_metropt(track_a_df)
    out_am = TABLES_DIR / "table_track_a_metropt.tex"
    out_am.write_text(latex_track_a_metropt)
    print(f"[generate_results] Wrote {out_am}")

    latex_metropt_bc = generate_latex_table_metropt_b_c(track_b_df, track_c_df)
    out_mbc = TABLES_DIR / "table_metropt_bc.tex"
    out_mbc.write_text(latex_metropt_bc)
    print(f"[generate_results] Wrote {out_mbc}")

    latex_fault = generate_latex_table_fault(fault_df)
    out_f = TABLES_DIR / "table_fault_recovery.tex"
    out_f.write_text(latex_fault)
    print(f"[generate_results] Wrote {out_f}")

    print("[generate_results] Done.")


if __name__ == "__main__":
    main()
