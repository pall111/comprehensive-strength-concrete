"""
Machine Learning pipeline package for concrete strength prediction.

Provides modular, reusable functions for training, evaluating, comparing,
and persisting regression models with hyperparameter tuning.
"""

from src.modeling.evaluator import (
    compare_models,
    compute_metrics,
    evaluate_model,
    get_best_model,
    repeated_cv_comparison,
    pairwise_significance_matrix,
)
from src.modeling.persistence import (
    load_model,
    load_model_metadata,
    save_all_models,
    save_model,
)
from src.modeling.pipeline import run_ml_pipeline
from src.modeling.preprocessing import build_preprocessing_pipeline, engineer_features, prepare_data
from src.modeling.trainer import (
    build_model_pipeline,
    cross_validate_model,
    get_model,
    train_all_models,
    train_model,
    tune_model,
)
from src.modeling.empirical import (
    benchmark_against_ml,
)
from src.modeling.uncertainty import (
    bootstrap_prediction_interval,
    plot_prediction_interval_curve,
)

__all__ = [
    # Pipeline
    "run_ml_pipeline",
    # Training
    "get_model",
    "build_model_pipeline",
    "train_model",
    "cross_validate_model",
    "tune_model",
    "train_all_models",
    # Evaluation
    "compute_metrics",
    "evaluate_model",
    "compare_models",
    "get_best_model",
    "repeated_cv_comparison",
    "pairwise_significance_matrix",
    # Empirical
    "benchmark_against_ml",
    # Uncertainty
    "bootstrap_prediction_interval",
    "plot_prediction_interval_curve",
    # Persistence
    "save_model",
    "load_model",
    "load_model_metadata",
    "save_all_models",
    # Preprocessing
    "build_preprocessing_pipeline",
    "engineer_features",
    "prepare_data",
]
