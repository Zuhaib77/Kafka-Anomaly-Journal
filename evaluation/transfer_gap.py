"""
Transfer gap analysis across Track A (source domain), Track B (zero-shot transfer),
and Track C (few-shot adaptation).

Gap definitions
---------------
gap_ab              : f1_pa_A - f1_pa_B   (zero-shot transfer gap)
gap_ac              : f1_pa_A - f1_pa_C   (few-shot residual gap, requires Track C)
gap_reduction_pct   : (gap_ab - gap_ac) / gap_ab * 100  (% of gap closed by Track C)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_COLS = {"dataset", "detector", "window_sec", "f1_pa"}

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"


def _load_and_validate(path: str | Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"Track {label} CSV '{path}' is missing required columns: {missing}"
        )
    df = df[list(_REQUIRED_COLS)].copy()
    df["f1_pa"] = pd.to_numeric(df["f1_pa"], errors="coerce")
    return df


def _merge_tracks(
    track_a: pd.DataFrame,
    track_b: pd.DataFrame,
    track_c: pd.DataFrame | None,
) -> pd.DataFrame:
    key = ["dataset", "detector", "window_sec"]

    merged = track_a.merge(
        track_b, on=key, suffixes=("_A", "_B"), how="inner"
    )

    if track_c is not None:
        merged = merged.merge(
            track_c.rename(columns={"f1_pa": "f1_pa_C"}),
            on=key,
            how="left",
        )

    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_transfer_gap(
    track_a_csv: str | Path,
    track_b_csv: str | Path,
    track_c_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute transfer gap metrics across all tracks.

    Parameters
    ----------
    track_a_csv:
        Path to Track A results CSV (source domain / in-distribution).
    track_b_csv:
        Path to Track B results CSV (zero-shot cross-domain transfer).
    track_c_csv:
        Path to Track C results CSV (few-shot adaptation).  Optional.

    Returns
    -------
    pd.DataFrame
        One row per (dataset, detector, window_sec) with columns:
        f1_pa_A, f1_pa_B, [f1_pa_C], gap_ab, [gap_ac], [gap_reduction_pct].
        Also saved to results/tables/transfer_gap.csv.
    """
    track_a = _load_and_validate(track_a_csv, "A")
    track_b = _load_and_validate(track_b_csv, "B")
    track_c = _load_and_validate(track_c_csv, "C") if track_c_csv is not None else None

    df = _merge_tracks(track_a, track_b, track_c)

    # --- core gap metrics ---------------------------------------------------
    df["gap_ab"] = df["f1_pa_A"] - df["f1_pa_B"]

    if track_c is not None and "f1_pa_C" in df.columns:
        df["gap_ac"] = df["f1_pa_A"] - df["f1_pa_C"]
        # Avoid division by zero; rows where gap_ab == 0 get NaN
        df["gap_reduction_pct"] = np.where(
            df["gap_ab"] != 0,
            (df["gap_ab"] - df["gap_ac"]) / df["gap_ab"] * 100.0,
            np.nan,
        )

    # --- save ---------------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "transfer_gap.csv"
    df.to_csv(out_path, index=False)

    # --- ranked console table -----------------------------------------------
    _print_ranked_table(df)

    return df


def _print_ranked_table(df: pd.DataFrame) -> None:
    """Print a concise ranked summary to stdout."""
    sort_col = "gap_reduction_pct" if "gap_reduction_pct" in df.columns else "gap_ab"
    ascending = sort_col == "gap_ab"  # smaller gap_ab first if no Track C
    ranked = df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)

    display_cols = [
        c for c in ["dataset", "detector", "window_sec", "f1_pa_A",
                     "f1_pa_B", "f1_pa_C", "gap_ab", "gap_ac", "gap_reduction_pct"]
        if c in ranked.columns
    ]

    float_cols = [c for c in display_cols if c not in {"dataset", "detector", "window_sec"}]
    fmt = {c: "{:.3f}".format for c in float_cols}

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.3f}".format)

    print("\n=== Transfer Gap Analysis (ranked by '{}') ===\n".format(sort_col))
    print(ranked[display_cols].to_string(index=True, formatters=fmt))

    print("\n--- Per-detector summary (mean gap_ab) ---")
    summary = (
        df.groupby("detector")["gap_ab"]
        .agg(mean_gap="mean", std_gap="std", count="count")
        .sort_values("mean_gap", ascending=False)
    )
    print(summary.to_string(float_format="{:.3f}".format))
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute transfer gap analysis across Track A, B, [C]."
    )
    parser.add_argument("track_a", help="Path to Track A results CSV")
    parser.add_argument("track_b", help="Path to Track B results CSV")
    parser.add_argument("--track_c", default=None, help="Path to Track C results CSV (optional)")
    args = parser.parse_args()

    result_df = compute_transfer_gap(args.track_a, args.track_b, args.track_c)
    print(f"\nSaved to: {RESULTS_DIR / 'transfer_gap.csv'}")
    print(f"Shape: {result_df.shape}")
