"""
Model training, cross-validation, and hyperparameter tuning.

Provides functions to instantiate models from the registry, perform
K-Fold cross-validation, and run RandomizedSearchCV for tuning.
"""

import importlib
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.modeling.config import (
    CV_FOLDS,
    CV_SCORING,
    MODEL_DEFAULTS,
    MODEL_REGISTRY,
    N_ITER_SEARCH,
    PARAM_GRIDS,
    RANDOM_STATE,
    SEARCH_CV_FOLDS,
    SEARCH_SCORING,
)
from src.modeling.preprocessing import build_preprocessing_pipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model instantiation
# ---------------------------------------------------------------------------


def get_model(
    name: str,
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """Instantiate a model by name from the registry.

    Parameters
    ----------
    name : str
        Model name (must be a key in MODEL_REGISTRY).
    params : dict, optional
        Override parameters. Merged with MODEL_DEFAULTS.

    Returns
    -------
    object
        Instantiated sklearn-compatible estimator.

    Raises
    ------
    ValueError
        If the model name is not in the registry.
    ImportError
        If the model's package is not installed.
    """
    if name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{name}'. Available: {available}"
        )

    module_path, class_name = MODEL_REGISTRY[name]

    try:
        module = importlib.import_module(module_path)
        model_class = getattr(module, class_name)
    except ImportError as exc:
        raise ImportError(
            f"Cannot import {class_name} from {module_path}. "
            f"Install the package: {exc}"
        ) from exc

    # Merge default params with user-provided params
    default_params = MODEL_DEFAULTS.get(name, {}).copy()
    if params:
        default_params.update(params)

    model = model_class(**default_params)
    logger.debug("Instantiated %s with params: %s", name, default_params)
    return model


def build_model_pipeline(
    model_name: str,
    features: Optional[List[str]] = None,
    model_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Build a full sklearn Pipeline (preprocessing + model).

    Parameters
    ----------
    model_name : str
        Name of the model from the registry.
    features : list of str, optional
        Feature columns for preprocessing.
    model_params : dict, optional
        Model hyperparameters.

    Returns
    -------
    Pipeline
        sklearn Pipeline with preprocessing and model steps.
    """
    preprocessor = build_preprocessing_pipeline(features)
    model = get_model(model_name, model_params)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    logger.info("Built pipeline: preprocessing -> %s", model_name)
    return pipeline


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Fit a model pipeline on training data.

    Parameters
    ----------
    pipeline : Pipeline
        sklearn Pipeline to fit.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.

    Returns
    -------
    Pipeline
        Fitted pipeline.
    """
    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    logger.info(
        "Model trained in %.2f seconds (%d samples).",
        elapsed, len(X_train),
    )
    return pipeline


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def cross_validate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: Optional[int] = None,
    scoring: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform K-Fold cross-validation.

    Parameters
    ----------
    pipeline : Pipeline
        sklearn Pipeline to evaluate.
    X : pd.DataFrame
        Feature data.
    y : pd.Series
        Target data.
    cv_folds : int, optional
        Number of folds (default from config).
    scoring : str, optional
        Scoring metric (default from config).

    Returns
    -------
    dict
        Keys: scores, mean, std, folds, scoring.
    """
    if cv_folds is None:
        cv_folds = CV_FOLDS
    if scoring is None:
        scoring = CV_SCORING

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    scores = cross_val_score(
        pipeline, X, y, cv=kf, scoring=scoring, n_jobs=-1
    )

    result = {
        "scores": scores.tolist(),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "folds": cv_folds,
        "scoring": scoring,
    }

    logger.info(
        "Cross-validation (%d-fold, %s): %.4f ± %.4f",
        cv_folds, scoring, result["mean"], result["std"],
    )
    return result


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------


def tune_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    features: Optional[List[str]] = None,
    n_iter: Optional[int] = None,
    cv_folds: Optional[int] = None,
    scoring: Optional[str] = None,
    param_grid: Optional[Dict[str, Any]] = None,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Tune a model using RandomizedSearchCV.

    Parameters
    ----------
    model_name : str
        Model name from the registry.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    features : list of str, optional
        Feature columns.
    n_iter : int, optional
        Number of random parameter combinations to try.
    cv_folds : int, optional
        Number of CV folds.
    scoring : str, optional
        Scoring metric for optimization.
    param_grid : dict, optional
        Custom parameter grid. Defaults to PARAM_GRIDS[model_name].

    Returns
    -------
    tuple of (Pipeline, dict)
        - Best fitted pipeline.
        - Tuning results dict with best_params, best_score, cv_results.
    """
    if n_iter is None:
        n_iter = N_ITER_SEARCH
    if cv_folds is None:
        cv_folds = SEARCH_CV_FOLDS
    if scoring is None:
        scoring = SEARCH_SCORING
    if param_grid is None:
        param_grid = PARAM_GRIDS.get(model_name, {})

    pipeline = build_model_pipeline(model_name, features)

    # If no parameters to tune, just train and return
    if not param_grid:
        logger.info(
            "No hyperparameters to tune for %s. Training directly.",
            model_name,
        )
        pipeline.fit(X_train, y_train)
        return pipeline, {"best_params": {}, "best_score": None}

    # Prefix params with 'model__' for pipeline
    prefixed_grid = {f"model__{k}": v for k, v in param_grid.items()}

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=prefixed_grid,
        n_iter=min(n_iter, _count_combinations(prefixed_grid)),
        scoring=scoring,
        cv=kf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )

    logger.info(
        "Tuning %s with RandomizedSearchCV (n_iter=%d, %d-fold CV)...",
        model_name, n_iter, cv_folds,
    )

    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start

    # Extract best params (remove 'model__' prefix)
    best_params = {
        k.replace("model__", ""): v
        for k, v in search.best_params_.items()
    }

    tuning_results = {
        "best_params": best_params,
        "best_score": float(search.best_score_),
        "scoring": scoring,
        "n_iter": n_iter,
        "cv_folds": cv_folds,
        "time_seconds": round(elapsed, 2),
    }

    logger.info(
        "Tuning complete for %s in %.1fs. Best score: %.4f",
        model_name, elapsed, search.best_score_,
    )
    logger.info("Best params: %s", best_params)

    return search.best_estimator_, tuning_results


# ---------------------------------------------------------------------------
# Train all models
# ---------------------------------------------------------------------------


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_names: Optional[List[str]] = None,
    features: Optional[List[str]] = None,
    tune: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Train and optionally tune all registered models.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    model_names : list of str, optional
        Models to train. Defaults to all in MODEL_REGISTRY.
    features : list of str, optional
        Feature columns.
    tune : bool
        Whether to perform hyperparameter tuning.

    Returns
    -------
    dict
        Mapping of model_name -> {pipeline, tuning_results, cv_results}.
    """
    if model_names is None:
        model_names = list(MODEL_REGISTRY.keys())

    results: Dict[str, Dict[str, Any]] = {}

    for name in model_names:
        logger.info("=" * 50)
        logger.info("Training: %s", name)
        logger.info("=" * 50)

        try:
            if tune:
                pipeline, tuning_results = tune_model(
                    name, X_train, y_train, features=features
                )
            else:
                pipeline = build_model_pipeline(name, features)
                pipeline.fit(X_train, y_train)
                tuning_results = {"best_params": {}, "best_score": None}

            # Cross-validate the best model
            cv_results = cross_validate_model(pipeline, X_train, y_train)

            results[name] = {
                "pipeline": pipeline,
                "tuning_results": tuning_results,
                "cv_results": cv_results,
            }

        except (ImportError, Exception) as exc:
            logger.error("Failed to train %s: %s", name, exc)
            results[name] = {"error": str(exc)}

    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_combinations(param_grid: Dict[str, list]) -> int:
    """Count total combinations in a parameter grid."""
    total = 1
    for values in param_grid.values():
        if isinstance(values, list):
            total *= len(values)
    return total
