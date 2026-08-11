"""
evaluation/metrics.py

Three F1 evaluation protocols for the IEEE IoT Journal anomaly detection paper.

Protocol 1 — F1_window  : Standard window-level binary classification.
Protocol 2 — F1_PA      : Point-Adjust (Xu et al. ICLR 2022, Tuli et al. VLDB 2022).
Protocol 3 — F1_PAK     : Strict PA%K (Kim et al. 2022), default K = 0.10.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

from pipeline.config import PA_K


# ---------------------------------------------------------------------------
# Segment utilities
# ---------------------------------------------------------------------------

def get_anomaly_segments(y_true: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start, end) inclusive index pairs for contiguous anomaly segments.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels (0 = normal, 1 = anomaly), shape (N,).

    Returns
    -------
    list[tuple[int, int]]
        Each tuple is (start_idx, end_idx) where both indices are inclusive.
    """
    y_true = np.asarray(y_true, dtype=int)
    segments: list[tuple[int, int]] = []
    in_segment = False
    start = 0
    for i, val in enumerate(y_true):
        if val == 1 and not in_segment:
            in_segment = True
            start = i
        elif val == 0 and in_segment:
            in_segment = False
            segments.append((start, i - 1))
    if in_segment:
        segments.append((start, len(y_true) - 1))
    return segments


# ---------------------------------------------------------------------------
# Point-Adjust / PA%K
# ---------------------------------------------------------------------------

def point_adjust(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k_pct: float = 0.0,
) -> np.ndarray:
    """Apply PA or PA%K adjustment to y_pred.

    For each contiguous anomaly segment in y_true:
    - PA  (k_pct=0.0) : if ANY prediction within the segment is 1, set ALL to 1.
    - PA%K (k_pct>0)  : only promote the full segment if the detected fraction
                        >= k_pct; otherwise leave predictions unchanged.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels, shape (N,).
    y_pred : np.ndarray
        Binary predictions before adjustment, shape (N,).
    k_pct : float
        Minimum fraction of the segment that must be detected to receive full
        credit. 0.0 = standard PA, 0.10 = PA%K with K=10%.

    Returns
    -------
    np.ndarray
        Adjusted binary prediction array, same shape as y_pred.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int).copy()

    segments = get_anomaly_segments(y_true)
    for start, end in segments:
        seg_pred = y_pred[start : end + 1]
        detected_fraction = seg_pred.sum() / len(seg_pred)
        if detected_fraction >= k_pct or (k_pct == 0.0 and detected_fraction > 0.0):
            y_pred[start : end + 1] = 1
    return y_pred


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_all_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict:
    """Compute window, PA, and PA%K F1 metrics plus ROC-AUC and PR-AUC.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels, shape (N,).
    y_score : np.ndarray
        Continuous anomaly scores (higher = more anomalous), shape (N,).
    threshold : float
        Decision boundary applied as y_pred = (y_score >= threshold).

    Returns
    -------
    dict
        Keys: f1_window, precision_window, recall_window,
              f1_pa, precision_pa, recall_pa,
              f1_pak, precision_pak, recall_pak,
              roc_auc, pr_auc, threshold_used.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    y_pred = (y_score >= threshold).astype(int)

    # --- Protocol 1: window-level ---
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    # --- Protocol 2: PA ---
    y_pred_pa = point_adjust(y_true, y_pred, k_pct=0.0)
    p_pa, r_pa, f1_pa, _ = precision_recall_fscore_support(
        y_true, y_pred_pa, average="binary", zero_division=0
    )

    # --- Protocol 3: PA%K ---
    y_pred_pak = point_adjust(y_true, y_pred, k_pct=PA_K)
    p_pak, r_pak, f1_pak, _ = precision_recall_fscore_support(
        y_true, y_pred_pak, average="binary", zero_division=0
    )

    # --- Curve metrics (score-based) ---
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))

    return {
        "f1_window": float(f1_w),
        "precision_window": float(p_w),
        "recall_window": float(r_w),
        "f1_pa": float(f1_pa),
        "precision_pa": float(p_pa),
        "recall_pa": float(r_pa),
        "f1_pak": float(f1_pak),
        "precision_pak": float(p_pak),
        "recall_pak": float(r_pak),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold_used": float(np.ravel([threshold])[0]),
    }


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------

def find_best_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: str = "f1_pa",
    n_candidates: int = 200,
) -> float:
    """Sweep candidate thresholds and return the one that maximises ``metric``.

    This is intended for supervised / validation-set use only. Do not apply to
    the held-out test set directly to avoid threshold over-fitting.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels, shape (N,).
    y_score : np.ndarray
        Continuous anomaly scores, shape (N,).
    metric : str
        One of "f1_window", "f1_pa", "f1_pak". Default "f1_pa".
    n_candidates : int
        Number of evenly-spaced thresholds to evaluate between
        [score.min(), score.max()].

    Returns
    -------
    float
        Threshold value that maximised ``metric``.

    Raises
    ------
    ValueError
        If ``metric`` is not one of the supported keys.
    """
    valid_metrics = {"f1_window", "f1_pa", "f1_pak"}
    if metric not in valid_metrics:
        raise ValueError(
            f"metric must be one of {valid_metrics}, got '{metric}'."
        )

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    candidates = np.linspace(y_score.min(), y_score.max(), n_candidates)
    best_threshold = float(candidates[0])
    best_value = -1.0

    for thresh in candidates:
        result = compute_all_metrics(y_true, y_score, threshold=float(thresh))
        value = result[metric]
        if value > best_value:
            best_value = value
            best_threshold = float(thresh)

    return best_threshold


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> dict:
    """Compute bootstrap confidence intervals for F1 under all three protocols.

    Resampling is performed at the window level with replacement. The CI is
    computed using the percentile method.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels, shape (N,).
    y_score : np.ndarray
        Continuous anomaly scores, shape (N,).
    threshold : float
        Fixed decision threshold (obtained from a separate validation set).
    n_bootstrap : int
        Number of bootstrap replicates. Default 1000.
    confidence : float
        Nominal coverage, e.g. 0.95 for 95% CI.

    Returns
    -------
    dict
        Keys: f1_window_ci, f1_pa_ci, f1_pak_ci.
        Each value is a dict with keys "lower", "upper", "mean".
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)

    rng = np.random.default_rng(seed=42)

    f1_w_samples: list[float] = []
    f1_pa_samples: list[float] = []
    f1_pak_samples: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        bt_true = y_true[idx]
        bt_score = y_score[idx]

        # Skip degenerate replicates (all-one class)
        if bt_true.sum() == 0 or bt_true.sum() == n:
            continue

        result = compute_all_metrics(bt_true, bt_score, threshold=threshold)
        f1_w_samples.append(result["f1_window"])
        f1_pa_samples.append(result["f1_pa"])
        f1_pak_samples.append(result["f1_pak"])

    alpha = 1.0 - confidence
    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)

    def _ci(samples: list[float]) -> dict:
        arr = np.asarray(samples)
        if len(arr) == 0:
            return {"lower": float("nan"), "upper": float("nan"), "mean": float("nan")}
        return {
            "lower": float(np.percentile(arr, lo_pct)),
            "upper": float(np.percentile(arr, hi_pct)),
            "mean": float(arr.mean()),
        }

    return {
        "f1_window_ci": _ci(f1_w_samples),
        "f1_pa_ci": _ci(f1_pa_samples),
        "f1_pak_ci": _ci(f1_pak_samples),
    }
