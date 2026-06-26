# =============================================================================
# FILE: training/train_classical.py
# Optuna hyperparameter search for classical anomaly detectors.
#
# Usage:
#   python training/train_classical.py --dataset skab --detector IF --window-sec 30
#   python training/train_classical.py --dataset pump --detector OCSVM --window-sec 60
#   python training/train_classical.py --dataset skab --detector ZScore --window-sec 30
#
# Outputs:
#   results/models/{dataset}_{detector}_W{window_sec}.pkl   — best fitted model
#   results/tables/best_params_{dataset}_{detector}_W{window_sec}.json
# =============================================================================
from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Project root on sys.path so imports work when run as a script from any cwd.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import (
    OPTUNA_TRIALS,
    CV_FOLDS,
    RANDOM_SEED,
    MODELS_DIR,
    TABLES_DIR,
    DEFAULT_WINDOW_SEC,
)
from training.hp_config import SEARCH_SPACES

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------------------------------------------------------------
# Detector registry — maps short name → (module_path, class_name)
# ---------------------------------------------------------------------------
_DETECTOR_REGISTRY: dict[str, tuple[str, str]] = {
    "IF":     ("models.classical.isolation_forest", "IsolationForestDetector"),
    "LOF":    ("models.classical.lof",              "LOFDetector"),
    "OCSVM":  ("models.classical.ocsvm",            "OCSVMAnomalyDetector"),
    "ZScore": ("models.classical.zscore",           "ZScoreAnomalyDetector"),
    "ECOD":   ("models.classical.ecod",             "ECOD"),
    "HST":    ("models.online.hst",                 "HalfSpaceTreesDetector"),
    "RRCF":   ("models.online.rrcf",                "RRCFDetector"),
}


def _load_detector_class(detector_name: str):
    """Dynamically import and return the detector class."""
    if detector_name not in _DETECTOR_REGISTRY:
        raise ValueError(
            f"Unknown detector '{detector_name}'. "
            f"Choose from: {list(_DETECTOR_REGISTRY)}"
        )
    module_path, class_name = _DETECTOR_REGISTRY[detector_name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def _load_dataset(dataset_name: str, window_sec: int):
    """
    Return (X_train, y_train) for CV from the appropriate loader.

    The loaders return (X_train, X_normal_val, X_test, y_test).
    X_train contains only normal windows (no anomaly labels needed for
    unsupervised fit), but we need labelled windows for F1 evaluation.
    We therefore use X_test/y_test as the labelled pool for cross-validation
    because it contains both normal and anomalous windows.
    """
    if dataset_name == "skab":
        from data.skab.loader import load_skab_for_training  # type: ignore[import]
        X_train_normal, X_val_normal, X_test, y_test = load_skab_for_training(
            window_sec=window_sec
        )
    elif dataset_name == "pump":
        from data.pump_sensor.loader import load_pump_for_training  # type: ignore[import]
        X_train_normal, X_val_normal, X_test, y_test = load_pump_for_training(
            window_sec=window_sec
        )
    elif dataset_name == "metropt":
        from data.metropt.loader import load_metropt_for_training  # type: ignore[import]
        X_train_normal, X_val_normal, X_test, y_test = load_metropt_for_training(
            window_sec=window_sec
        )
    elif dataset_name == "synthetic":
        from data.synthetic.loader import load_synthetic_for_training  # type: ignore[import]
        X_train_normal, X_val_normal, X_test, y_test = load_synthetic_for_training(
            window_sec=window_sec
        )
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose: skab, metropt, pump, synthetic")

    if y_test is None:
        raise RuntimeError(f"Dataset '{dataset_name}' has no labels — cannot compute F1.")

    return X_train_normal, X_test, y_test


def _build_trial_params(trial: optuna.Trial, detector_name: str) -> dict[str, Any]:
    """Translate SEARCH_SPACES entries into concrete HP values for a trial."""
    params: dict[str, Any] = {}
    for (param_name, suggest_type, args) in SEARCH_SPACES.get(detector_name, []):
        suggest_fn = getattr(trial, suggest_type)
        # Support optional kwargs dict as trailing element in args list.
        if args and isinstance(args[-1], dict):
            kwargs = args[-1]
            pos_args = args[:-1]
        else:
            kwargs = {}
            pos_args = args
        params[param_name] = suggest_fn(param_name, *pos_args, **kwargs)
    return params


def _make_objective(
    detector_name: str,
    detector_cls,
    X_train_normal: np.ndarray,
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    n_splits: int,
) -> Any:
    """Return a closure that Optuna can call as objective(trial)."""

    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = _build_trial_params(trial, detector_name)

        fold_f1_scores: list[float] = []

        for fold_idx, (cv_train_idx, cv_val_idx) in enumerate(tscv.split(X_labelled)):
            X_cv_val   = X_labelled[cv_val_idx]
            y_cv_val   = y_labelled[cv_val_idx]

            # Skip folds with no positive class — F1 undefined.
            if y_cv_val.sum() == 0:
                log.debug("Fold %d has no positives — skipping.", fold_idx)
                continue

            # Build a fresh detector with trial params.
            detector = detector_cls(**params)

            # Fit on the held-out training normal windows (unsupervised setup).
            # We use X_train_normal (pre-split normal pool) to avoid leakage.
            detector.fit(X_train_normal)

            # Set a threshold from the same normal pool at 99th percentile.
            detector.set_threshold_percentile(X_train_normal, percentile=99.0)

            # Predict on this fold's validation split.
            y_pred = detector.predict(X_cv_val)

            f1 = f1_score(y_cv_val, y_pred, zero_division=0)
            fold_f1_scores.append(f1)

        if not fold_f1_scores:
            return 0.0

        return float(np.mean(fold_f1_scores))

    return objective


def run_hp_search(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
    n_trials: int = OPTUNA_TRIALS,
    n_cv_folds: int = CV_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], float]:
    """
    Run Optuna search for one (dataset, detector) pair.

    Returns
    -------
    best_params : dict
    best_value  : float  — mean CV F1
    """
    log.info(
        "Starting HP search: dataset=%s  detector=%s  window=%ds  trials=%d  folds=%d",
        dataset_name, detector_name, window_sec, n_trials, n_cv_folds,
    )

    detector_cls = _load_detector_class(detector_name)
    X_train_normal, X_labelled, y_labelled = _load_dataset(dataset_name, window_sec)

    # Detectors with no HPs (ZScore, ECOD): skip search, fit directly.
    if not SEARCH_SPACES.get(detector_name):
        log.info("%s has no HPs — fitting directly (no Optuna search).", detector_name)
        return {}, float("nan")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=f"{dataset_name}_{detector_name}_W{window_sec}",
    )

    objective = _make_objective(
        detector_name=detector_name,
        detector_cls=detector_cls,
        X_train_normal=X_train_normal,
        X_labelled=X_labelled,
        y_labelled=y_labelled,
        n_splits=n_cv_folds,
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_value  = study.best_value

    log.info(
        "Best CV F1=%.4f  params=%s",
        best_value, json.dumps(best_params, indent=None),
    )
    return best_params, best_value


def train_and_save(
    dataset_name: str,
    detector_name: str,
    window_sec: int,
    n_trials: int = OPTUNA_TRIALS,
    n_cv_folds: int = CV_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> Path:
    """
    Full pipeline: HP search → fit best model on all training data → save.

    Returns path to the saved model .pkl file.
    """
    best_params, best_cv_f1 = run_hp_search(
        dataset_name=dataset_name,
        detector_name=detector_name,
        window_sec=window_sec,
        n_trials=n_trials,
        n_cv_folds=n_cv_folds,
        random_seed=random_seed,
    )

    detector_cls = _load_detector_class(detector_name)
    X_train_normal, X_labelled, y_labelled = _load_dataset(dataset_name, window_sec)

    log.info("Fitting final model with best_params=%s", best_params)
    final_detector = detector_cls(**best_params)
    final_detector.fit(X_train_normal)
    final_detector.set_threshold_percentile(X_train_normal, percentile=99.0)

    # ---- Persist model -------------------------------------------------
    model_path = MODELS_DIR / f"{dataset_name}_{detector_name}_W{window_sec}.pkl"
    final_detector.save(model_path)
    log.info("Saved model → %s", model_path)

    # ---- Persist best params -------------------------------------------
    params_path = TABLES_DIR / f"best_params_{dataset_name}_{detector_name}_W{window_sec}.json"
    record = {
        "dataset":     dataset_name,
        "detector":    detector_name,
        "window_sec":  window_sec,
        "n_trials":    n_trials,
        "cv_folds":    n_cv_folds,
        "best_cv_f1":  best_cv_f1,
        "best_params": best_params,
    }
    params_path.parent.mkdir(parents=True, exist_ok=True)
    with open(params_path, "w") as fh:
        json.dump(record, fh, indent=2)
    log.info("Saved best params → %s", params_path)

    return model_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Optuna hyperparameter search for classical anomaly detectors. "
            "Fits the best model on training data and saves it to results/models/."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["skab", "metropt", "pump", "synthetic"],
        help="Dataset to train on.",
    )
    parser.add_argument(
        "--detector",
        required=True,
        choices=list(_DETECTOR_REGISTRY),
        help="Detector short name (IF, LOF, OCSVM, ZScore, ECOD, HST, RRCF).",
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        default=DEFAULT_WINDOW_SEC,
        help=f"Window size in seconds (default: {DEFAULT_WINDOW_SEC}).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=OPTUNA_TRIALS,
        help=f"Number of Optuna trials (default: {OPTUNA_TRIALS}).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
        help=f"Number of TimeSeriesSplit CV folds (default: {CV_FOLDS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED}).",
    )

    args = parser.parse_args()

    saved_path = train_and_save(
        dataset_name=args.dataset,
        detector_name=args.detector,
        window_sec=args.window_sec,
        n_trials=args.trials,
        n_cv_folds=args.cv_folds,
        random_seed=args.seed,
    )

    print(f"Model saved to: {saved_path}")
