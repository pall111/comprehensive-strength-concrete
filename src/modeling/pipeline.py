"""
End-to-end ML pipeline orchestration.

Ties together data preparation, model training, evaluation, comparison,
and persistence into a single callable workflow.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.modeling.config import ENGINEERED_FEATURES, FEATURES, MODELS_DIR, RESULTS_DIR, TARGET
from src.modeling.evaluator import compare_models, get_best_model
from src.modeling.persistence import save_all_models, save_model
from src.modeling.preprocessing import prepare_data
from src.modeling.trainer import train_all_models

logger = logging.getLogger(__name__)


def run_ml_pipeline(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    target: Optional[str] = None,
    model_names: Optional[List[str]] = None,
    tune: bool = True,
    save_models: bool = True,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute the full ML pipeline end-to-end.

    Workflow:
    1. Prepare data (train/test split).
    2. Train all models (with optional hyperparameter tuning).
    3. Evaluate models on test set.
    4. Compare and select the best model.
    5. Save models and results.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with features and target.
    features : list of str, optional
        Feature column names. Defaults to config.FEATURES.
    target : str, optional
        Target column name. Defaults to config.TARGET.
    model_names : list of str, optional
        Models to train. Defaults to all registered models.
    tune : bool
        Whether to tune hyperparameters (default: True).
    save_models : bool
        Whether to save trained models to disk (default: True).
    output_dir : str or Path, optional
        Base directory for model/result output.

    Returns
    -------
    dict
        Keys:
        - trained_models: dict of model_name -> training results
        - comparison_table: DataFrame ranking all models
        - best_model: dict with name, pipeline, metrics
        - X_train, X_test, y_train, y_test: split data
        - saved_paths: dict of model_name -> file path (if saved)
    """
    if features is None:
        features = ENGINEERED_FEATURES
    if target is None:
        target = TARGET

    models_dir = Path(output_dir or MODELS_DIR)
    results_dir = Path(RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("STARTING ML PIPELINE")
    logger.info("Features: %s", features)
    logger.info("Target:   %s", target)
    logger.info("Tuning:   %s", tune)
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Prepare data
    # ------------------------------------------------------------------
    logger.info("[1/5] Preparing data...")
    X_train, X_test, y_train, y_test = prepare_data(
        df, features=features, target=target
    )

    # ------------------------------------------------------------------
    # Step 2: Train models
    # ------------------------------------------------------------------
    logger.info("[2/5] Training models...")
    trained_models = train_all_models(
        X_train, y_train, model_names=model_names, features=features, tune=tune
    )

    # ------------------------------------------------------------------
    # Step 3: Compare models
    # ------------------------------------------------------------------
    logger.info("[3/5] Comparing models...")
    best_result = get_best_model(trained_models, X_test, y_test)

    # ------------------------------------------------------------------
    # Step 4: Save models
    # ------------------------------------------------------------------
    saved_paths: Dict[str, Path] = {}
    if save_models:
        logger.info("[4/5] Saving models...")
        saved_paths = save_all_models(trained_models, output_dir=models_dir)

        # Save best model separately for easy access
        save_model(
            pipeline=best_result["pipeline"],
            model_name="best_model",
            output_dir=models_dir,
            metadata={
                "model_name": best_result["model_name"],
                "metrics": best_result["metrics"],
            },
        )

    # ------------------------------------------------------------------
    # Step 5: Save comparison results
    # ------------------------------------------------------------------
    logger.info("[5/5] Saving results...")
    comparison_table = best_result["comparison_table"]
    results_path = results_dir / "model_comparison.csv"
    comparison_table.to_csv(results_path, index=False)
    logger.info("Comparison table saved: %s", results_path)

    logger.info("=" * 70)
    logger.info("ML PIPELINE COMPLETE")
    logger.info("Best model: %s", best_result["model_name"])
    logger.info("Best R²:    %.4f", best_result["metrics"]["R2"])
    logger.info("Best RMSE:  %.4f", best_result["metrics"]["RMSE"])
    logger.info("=" * 70)

    return {
        "trained_models": trained_models,
        "comparison_table": comparison_table,
        "best_model": best_result,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "saved_paths": saved_paths,
    }
