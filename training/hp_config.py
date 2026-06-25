# =============================================================================
# FILE: training/hp_config.py
# Optuna hyperparameter search spaces for classical anomaly detectors.
#
# Format per entry:
#   (param_name, suggest_type, args)
#
#   suggest_type is a str matching the Optuna Trial method:
#     "suggest_categorical", "suggest_int", "suggest_float"
#
#   args is a list of positional arguments forwarded to that method
#   (after the param_name).  For suggest_float the optional kwargs
#   `log=True` can be encoded by appending {"log": True} as the last
#   element — train_classical.py will pop and pass it as **kwargs.
# =============================================================================

SEARCH_SPACES: dict[str, list[tuple]] = {
    # ------------------------------------------------------------------
    # Isolation Forest
    # ------------------------------------------------------------------
    "IF": [
        ("n_estimators",  "suggest_categorical", [[100, 200, 500]]),
        ("contamination", "suggest_float",        [0.05, 0.45]),
        ("max_features",  "suggest_float",        [0.5, 1.0]),
    ],

    # ------------------------------------------------------------------
    # Local Outlier Factor
    # ------------------------------------------------------------------
    "LOF": [
        ("n_neighbors", "suggest_int",         [5, 100]),
        ("metric",      "suggest_categorical", [["euclidean", "manhattan", "cosine"]]),
    ],

    # ------------------------------------------------------------------
    # One-Class SVM
    # ------------------------------------------------------------------
    "OCSVM": [
        ("kernel", "suggest_categorical", [["rbf", "poly"]]),
        ("nu",     "suggest_float",       [0.01, 0.5]),
        ("gamma",  "suggest_categorical", [["scale", "auto"]]),
    ],

    # ------------------------------------------------------------------
    # Z-Score — no tunable hyperparameters
    # ------------------------------------------------------------------
    "ZScore": [],

    # ------------------------------------------------------------------
    # ECOD — no tunable hyperparameters (key paper advantage: zero HPs)
    # ------------------------------------------------------------------
    "ECOD": [],

    # ------------------------------------------------------------------
    # HST — default params, no HP search (streaming-native; simple tree)
    # ------------------------------------------------------------------
    "HST": [],

    # ------------------------------------------------------------------
    # RRCF — default params, no HP search (streaming-native; forest)
    # ------------------------------------------------------------------
    "RRCF": [],
}
