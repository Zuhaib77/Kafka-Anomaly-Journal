"""
Statistical validation suite for IIoT anomaly detection benchmark results.

Functions
---------
power_analysis          : Minimum sample size for two-sample t-test.
friedman_test           : Non-parametric Friedman test across detectors.
pairwise_wilcoxon       : Bonferroni-corrected Wilcoxon signed-rank vs control.
cohens_d                : Cohen's d effect size.
run_full_stats          : Orchestrator — runs all tests and saves results.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats as ss

try:
    from statsmodels.stats.power import TTestIndPower
    _HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    _HAS_STATSMODELS = False
    warnings.warn("statsmodels not installed; power_analysis will be unavailable.")

try:
    import pingouin as pg
    _HAS_PINGOUIN = True
except ImportError:
    _HAS_PINGOUIN = False

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"

# ---------------------------------------------------------------------------
# 1. Power analysis
# ---------------------------------------------------------------------------

def power_analysis(
    observed_std: float,
    min_detectable_diff: float = 2.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Return minimum N (per group) for a two-sample independent t-test.

    Parameters
    ----------
    observed_std:
        Pooled standard deviation estimated from pilot/historical data.
    min_detectable_diff:
        Smallest F1-PA difference (percentage points) worth detecting.
    alpha:
        Type-I error rate.
    power:
        Desired statistical power (1 - beta).

    Returns
    -------
    int
        Minimum samples per group, rounded up.
    """
    if not _HAS_STATSMODELS:
        raise ImportError("statsmodels is required for power_analysis.")

    if observed_std <= 0:
        raise ValueError("observed_std must be positive.")
    if min_detectable_diff <= 0:
        raise ValueError("min_detectable_diff must be positive.")

    effect_size = min_detectable_diff / observed_std  # Cohen's d
    analysis = TTestIndPower()
    n = analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        alternative="two-sided",
    )
    n_val = float(np.ravel([n])[0])
    if not np.isfinite(n_val):
        raise ValueError("Power analysis did not converge to a finite solution.")
    return int(np.ceil(n_val))


# ---------------------------------------------------------------------------
# 2. Friedman test
# ---------------------------------------------------------------------------

def friedman_test(
    results_df: pd.DataFrame,
    alpha: float = 0.05,
) -> dict:
    """Non-parametric Friedman test: detector is treatment, (dataset x window) is block.

    Parameters
    ----------
    results_df:
        DataFrame with columns [detector, dataset, window_sec, f1_pak].
    alpha:
        Significance threshold.

    Returns
    -------
    dict
        Keys: statistic, p_value, reject_h0, df (degrees of freedom), n_blocks.
    """
    required = {"detector", "dataset", "window_sec", "f1_pak"}
    _check_cols(results_df, required, "friedman_test")

    # Build block x treatment matrix
    # block = (dataset, window_sec) combination
    df = results_df.copy()
    df["block"] = df["dataset"].astype(str) + "__" + df["window_sec"].astype(str)

    pivot = df.pivot_table(index="block", columns="detector", values="f1_pak", aggfunc="mean")
    pivot = pivot.dropna()

    if pivot.shape[0] < 2:
        raise ValueError(
            "Friedman test requires at least 2 complete blocks (dataset x window combinations)."
        )
    if pivot.shape[1] < 2:
        raise ValueError(
            "Friedman test requires at least 2 detectors (treatments)."
        )

    groups = [pivot[col].values for col in pivot.columns]
    statistic, p_value = ss.friedmanchisquare(*groups)

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "reject_h0": bool(p_value < alpha),
        "df": int(pivot.shape[1] - 1),
        "n_blocks": int(pivot.shape[0]),
        "n_detectors": int(pivot.shape[1]),
    }


# ---------------------------------------------------------------------------
# 3. Pairwise Wilcoxon with Bonferroni correction
# ---------------------------------------------------------------------------

def pairwise_wilcoxon(
    results_df: pd.DataFrame,
    control_detector: str = "ZScore",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Bonferroni-corrected Wilcoxon signed-rank test: each detector vs control.

    Parameters
    ----------
    results_df:
        DataFrame with columns [detector, dataset, window_sec, f1_pak].
    control_detector:
        Baseline detector name to compare all others against.
    alpha:
        Family-wise error rate before Bonferroni correction.

    Returns
    -------
    pd.DataFrame
        Columns: [detector, statistic, p_value, p_corrected, significant].
        Sorted by p_corrected ascending.
    """
    required = {"detector", "dataset", "window_sec", "f1_pak"}
    _check_cols(results_df, required, "pairwise_wilcoxon")

    if control_detector not in results_df["detector"].unique():
        raise ValueError(
            f"Control detector '{control_detector}' not found in results_df. "
            f"Available: {sorted(results_df['detector'].unique())}"
        )

    key = ["dataset", "window_sec"]
    pivot = results_df.pivot_table(
        index=key, columns="detector", values="f1_pak", aggfunc="mean"
    )

    comparators = [d for d in pivot.columns if d != control_detector]
    if not comparators:
        raise ValueError("No detectors found besides the control detector.")

    control_scores = pivot[control_detector].dropna()

    rows = []
    for det in comparators:
        if det not in pivot.columns:
            continue
        common_idx = pivot[[control_detector, det]].dropna().index
        x = pivot.loc[common_idx, control_detector].values
        y = pivot.loc[common_idx, det].values

        if len(x) < 2:
            rows.append(
                {
                    "detector": det,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "n_pairs": len(x),
                }
            )
            continue

        stat, pval = ss.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
        rows.append(
            {
                "detector": det,
                "statistic": float(stat),
                "p_value": float(pval),
                "n_pairs": int(len(x)),
            }
        )

    result = pd.DataFrame(rows)

    # Bonferroni correction
    m = result["p_value"].notna().sum()
    result["p_corrected"] = (result["p_value"] * m).clip(upper=1.0)
    result["significant"] = result["p_corrected"] < alpha
    result = result.sort_values("p_corrected").reset_index(drop=True)

    return result


# ---------------------------------------------------------------------------
# 4. Cohen's d
# ---------------------------------------------------------------------------

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Cohen's d effect size between two independent groups.

    Uses pooled standard deviation (equal-variance assumption).

    Parameters
    ----------
    group1, group2:
        1-D arrays of numeric observations.

    Returns
    -------
    float
        Cohen's d (signed: positive when group1 > group2).
    """
    g1 = np.asarray(group1, dtype=float)
    g2 = np.asarray(group2, dtype=float)

    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan

    mean_diff = np.mean(g1) - np.mean(g2)
    pooled_std = np.sqrt(
        ((n1 - 1) * np.var(g1, ddof=1) + (n2 - 1) * np.var(g2, ddof=1))
        / (n1 + n2 - 2)
    )

    if pooled_std == 0:
        return 0.0

    return float(mean_diff / pooled_std)


# ---------------------------------------------------------------------------
# 5. Orchestrator
# ---------------------------------------------------------------------------

def run_full_stats(
    track_a_csv: str | Path,
    output_csv: Optional[str | Path] = None,
    control_detector: str = "ZScore",
    alpha: float = 0.05,
    power_target: float = 0.80,
    min_detectable_diff: float = 2.5,
) -> dict:
    """Run the full statistical validation suite on Track A results.

    Steps
    -----
    1. Load CSV and validate columns.
    2. Power analysis (observed std from f1_pa column).
    3. Friedman omnibus test.
    4. Pairwise Wilcoxon with Bonferroni correction vs control_detector.
    5. Cohen's d for each detector vs control.
    6. Save combined table to results/tables/statistical_tests.csv.

    Parameters
    ----------
    track_a_csv:
        Path to Track A results CSV with columns [dataset, detector, window_sec, f1_pak].
    output_csv:
        Override save path.  Defaults to results/tables/statistical_tests.csv.
    control_detector:
        Baseline detector for pairwise comparisons.
    alpha:
        Significance threshold used for Friedman and Wilcoxon tests.
    power_target:
        Desired power for power_analysis.
    min_detectable_diff:
        Minimum detectable F1-PA difference (pp) for power_analysis.

    Returns
    -------
    dict
        Summary with keys: power_analysis, friedman, wilcoxon_table (DataFrame),
        cohens_d_table (DataFrame).
    """
    df = pd.read_csv(track_a_csv)
    _check_cols(df, {"dataset", "detector", "window_sec", "f1_pak"}, "run_full_stats")
    df["f1_pak"] = pd.to_numeric(df["f1_pak"], errors="coerce")

    summary: dict = {}

    # --- power analysis -----------------------------------------------------
    observed_std = float(df["f1_pak"].std(ddof=1))
    if _HAS_STATSMODELS and observed_std > 0:
        n_required = power_analysis(
            observed_std=observed_std,
            min_detectable_diff=min_detectable_diff,
            alpha=alpha,
            power=power_target,
        )
        summary["power_analysis"] = {
            "observed_std": round(observed_std, 4),
            "min_detectable_diff": min_detectable_diff,
            "alpha": alpha,
            "power": power_target,
            "n_required_per_group": n_required,
        }
    else:
        summary["power_analysis"] = {
            "observed_std": round(observed_std, 4),
            "note": "statsmodels not available or std=0; skipped.",
        }

    # --- Friedman test ------------------------------------------------------
    try:
        friedman_result = friedman_test(df, alpha=alpha)
        summary["friedman"] = friedman_result
    except Exception as exc:
        summary["friedman"] = {"error": str(exc)}

    # --- pairwise Wilcoxon --------------------------------------------------
    try:
        wilcoxon_df = pairwise_wilcoxon(df, control_detector=control_detector, alpha=alpha)
        summary["wilcoxon_table"] = wilcoxon_df
    except Exception as exc:
        wilcoxon_df = pd.DataFrame()
        summary["wilcoxon_table"] = wilcoxon_df
        summary["wilcoxon_error"] = str(exc)

    # --- Cohen's d ----------------------------------------------------------
    cd_rows = []
    detectors = [d for d in df["detector"].unique() if d != control_detector]
    control_vals = df.loc[df["detector"] == control_detector, "f1_pak"].dropna().values

    for det in detectors:
        det_vals = df.loc[df["detector"] == det, "f1_pak"].dropna().values
        d_val = cohens_d(det_vals, control_vals)
        cd_rows.append({"detector": det, "cohens_d": round(d_val, 4) if not np.isnan(d_val) else np.nan})

    cohens_d_df = pd.DataFrame(cd_rows).sort_values("cohens_d", ascending=False).reset_index(drop=True)
    summary["cohens_d_table"] = cohens_d_df

    # --- merge and save -----------------------------------------------------
    combined = _build_combined_table(wilcoxon_df, cohens_d_df, summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = Path(output_csv) if output_csv else RESULTS_DIR / "statistical_tests.csv"
    combined.to_csv(save_path, index=False)

    # --- print ---------------------------------------------------------------
    _print_summary(summary, save_path)

    return summary


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_cols(df: pd.DataFrame, required: set, fn_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{fn_name}: DataFrame missing required columns: {missing}")


def _build_combined_table(
    wilcoxon_df: pd.DataFrame,
    cohens_d_df: pd.DataFrame,
    summary: dict,
) -> pd.DataFrame:
    """Merge Wilcoxon and Cohen's d tables into a single exportable DataFrame."""
    if wilcoxon_df.empty and cohens_d_df.empty:
        return pd.DataFrame()

    if wilcoxon_df.empty:
        combined = cohens_d_df.copy()
    elif cohens_d_df.empty:
        combined = wilcoxon_df.copy()
    else:
        combined = wilcoxon_df.merge(cohens_d_df, on="detector", how="outer")

    # Attach scalar Friedman results as repeated columns for traceability
    friedman = summary.get("friedman", {})
    for col in ("statistic", "p_value", "reject_h0"):
        val = friedman.get(col)
        if val is not None:
            combined[f"friedman_{col}"] = val

    return combined


def _print_summary(summary: dict, save_path: Path) -> None:
    print("\n========== Statistical Validation Suite ==========\n")

    pa = summary.get("power_analysis", {})
    print("[Power Analysis]")
    for k, v in pa.items():
        print(f"  {k}: {v}")

    print("\n[Friedman Omnibus Test]")
    for k, v in summary.get("friedman", {}).items():
        print(f"  {k}: {v}")

    wt = summary.get("wilcoxon_table", pd.DataFrame())
    if not isinstance(wt, pd.DataFrame) or wt.empty:
        print("\n[Pairwise Wilcoxon] No results.")
    else:
        print("\n[Pairwise Wilcoxon (Bonferroni-corrected) vs control]")
        pd.set_option("display.float_format", "{:.4f}".format)
        print(wt.to_string(index=False))

    cd = summary.get("cohens_d_table", pd.DataFrame())
    if not isinstance(cd, pd.DataFrame) or cd.empty:
        print("\n[Cohen's d] No results.")
    else:
        print("\n[Cohen's d (detector vs control)]")
        print(cd.to_string(index=False))

    print(f"\nResults saved to: {save_path}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run full statistical validation suite on Track A results."
    )
    parser.add_argument("track_a_csv", help="Path to Track A results CSV")
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Override output CSV path (default: results/tables/statistical_tests.csv)",
    )
    parser.add_argument(
        "--control",
        default="ZScore",
        metavar="DETECTOR",
        help="Control detector for pairwise comparisons (default: ECOD)",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--min_diff", type=float, default=2.5,
                        help="Minimum detectable F1-PAK difference in percentage points")
    args = parser.parse_args()

    run_full_stats(
        track_a_csv=args.track_a_csv,
        output_csv=args.output_csv,
        control_detector=args.control,
        alpha=args.alpha,
        power_target=args.power,
        min_detectable_diff=args.min_diff,
    )
