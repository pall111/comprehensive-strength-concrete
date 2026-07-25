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
N_ITER_SEARCH: int = 50
SEARCH_SCORING: str = "neg_mean_squared_error"
SEARCH_CV_FOLDS: int = 5

# ---------------------------------------------------------------------------
# Model registry: name -> (import path, class name)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "LinearRegression": ("sklearn.linear_model", "LinearRegression"),
    "RandomForest": ("sklearn.ensemble", "RandomForestRegressor"),
    "XGBoost": ("xgboost", "XGBRegressor"),
    "CatBoost": ("catboost", "CatBoostRegressor"),
    "LightGBM": ("lightgbm", "LGBMRegressor"),
}

# ---------------------------------------------------------------------------
# Hyperparameter search spaces for RandomizedSearchCV
# ---------------------------------------------------------------------------
PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "LinearRegression": {
        # No hyperparameters to tune for basic linear regression
    },
    "RandomForest": {
        "n_estimators": [100, 200, 300, 500, 700],
        "max_depth": [None, 5, 10, 15, 20, 30],
        "min_samples_split": [2, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2", None],
        "bootstrap": [True, False],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, 9, 12],
        "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
        "min_child_weight": [1, 3, 5, 7],
    },
    "CatBoost": {
        "iterations": [200, 300, 500, 700],
        "depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "l2_leaf_reg": [1, 3, 5, 7, 9],
        "bagging_temperature": [0, 0.5, 1.0, 2.0],
        "random_strength": [0, 0.5, 1.0, 2.0],
    },
    "LightGBM": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [-1, 5, 10, 15, 20],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [15, 31, 63, 127],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0, 0.01, 0.1, 1.0],
        "min_child_samples": [5, 10, 20, 30],
    },
}

# ---------------------------------------------------------------------------
# Default model instantiation kwargs (non-tunable fixed params)
# ---------------------------------------------------------------------------
MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "LinearRegression": {},
    "RandomForest": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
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
# Output paths
# ---------------------------------------------------------------------------
MODELS_DIR: str = "models"
RESULTS_DIR: str = "results"
