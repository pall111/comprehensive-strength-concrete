"""
Configuration for the machine learning pipeline.

Defines feature columns, target column, model registry, hyperparameter
search spaces, and cross-validation settings.
"""

from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Feature / Target specification
# ---------------------------------------------------------------------------
FEATURES: List[str] = [
    "Replacement_Percentage",
    "Water_Cement_Ratio",
    "Age",
]

# Engineered features added during preprocessing
ENGINEERED_FEATURES: List[str] = [
    "Replacement_Percentage",
    "Water_Cement_Ratio",
    "Age",
    "WC_x_Age",                # W/C ratio × Age interaction
    "Replacement_x_Age",       # Replacement % × Age interaction
    "Replacement_x_WC",        # Replacement % × W/C interaction
    "Age_squared",             # Non-linear age effect
    "Replacement_squared",     # Non-linear replacement effect
    "Sand_Percentage",         # 100 - Replacement% (remaining natural sand)
    "Log_Age",                 # Log transform of age
]

TARGET: str = "Strength"

# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
CV_FOLDS: int = 5
CV_SCORING: str = "r2"  # Primary metric for CV

# ---------------------------------------------------------------------------
# RandomizedSearchCV
# ---------------------------------------------------------------------------
N_ITER_SEARCH: int = 30
SEARCH_SCORING: str = "neg_mean_squared_error"
SEARCH_CV_FOLDS: int = 3

# ---------------------------------------------------------------------------
# Model registry: name -> (import path, class name)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "LinearRegression": ("sklearn.linear_model", "LinearRegression"),
    "Ridge": ("sklearn.linear_model", "Ridge"),
    "RandomForest": ("sklearn.ensemble", "RandomForestRegressor"),
    "GradientBoosting": ("sklearn.ensemble", "GradientBoostingRegressor"),
    "XGBoost": ("xgboost", "XGBRegressor"),
    "CatBoost": ("catboost", "CatBoostRegressor"),
    "LightGBM": ("lightgbm", "LGBMRegressor"),
}

# ---------------------------------------------------------------------------
# Hyperparameter search spaces for RandomizedSearchCV
# ---------------------------------------------------------------------------
PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "LinearRegression": {},
    "Ridge": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "RandomForest": {
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [None, 10, 15, 20, 30, 50],
        "min_samples_split": [2, 3, 5, 10],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", "log2", None, 0.7, 0.8],
        "bootstrap": [True, False],
    },
    "GradientBoosting": {
        "n_estimators": [200, 300, 500, 700],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [3, 5, 7, 9, 12],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.001, 0.01, 0.1, 1.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
        "min_child_weight": [1, 3, 5, 7],
        "gamma": [0, 0.1, 0.3, 0.5, 1.0],
    },
    "CatBoost": {
        "iterations": [300, 500, 700, 1000],
        "depth": [4, 6, 8, 10, 12],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "l2_leaf_reg": [1, 3, 5, 7, 9],
        "bagging_temperature": [0, 0.5, 1.0, 2.0],
        "random_strength": [0, 0.5, 1.0, 2.0],
        "border_count": [32, 64, 128, 254],
    },
    "LightGBM": {
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [-1, 5, 10, 15, 20],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "num_leaves": [15, 31, 63, 127, 255],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.001, 0.01, 0.1, 1.0],
        "reg_lambda": [0, 0.001, 0.01, 0.1, 1.0],
        "min_child_samples": [5, 10, 20, 30, 50],
        "min_split_gain": [0, 0.01, 0.1],
    },
}

# ---------------------------------------------------------------------------
# Default model instantiation kwargs (non-tunable fixed params)
# ---------------------------------------------------------------------------
MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "LinearRegression": {},
    "Ridge": {},
    "RandomForest": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "GradientBoosting": {
        "random_state": RANDOM_STATE,
    },
    "XGBoost": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": 0,
    },
    "CatBoost": {
        "random_seed": RANDOM_STATE,
        "verbose": 0,
    },
    "LightGBM": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": -1,
    },
}

# ---------------------------------------------------------------------------
# Accuracy tolerance thresholds (for classification-style metrics on regression)
# ---------------------------------------------------------------------------
ACCURACY_TOLERANCES: List[float] = [2.0, 3.0, 5.0]  # MPa

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
MODELS_DIR: str = "models"
RESULTS_DIR: str = "results"
