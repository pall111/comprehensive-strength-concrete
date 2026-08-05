"""
Model evaluation and comparison utilities.

Computes regression metrics (R², RMSE, MAE, MAPE) and provides
comparison functions to determine the best model.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute comprehensive regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted target values.

    Returns
    -------
    dict
        Keys: R2, Adj_R2, RMSE, MAE, MAPE, Explained_Variance,
              Accuracy_2MPa, Accuracy_3MPa, Accuracy_5MPa.
    """
    from sklearn.metrics import explained_variance_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = mean_absolute_error(y_true, y_pred)
    mape = _mean_absolute_percentage_error(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)

    # Accuracy within tolerance (% of predictions within ±X MPa)
    errors = np.abs(y_true - y_pred)
    acc_2 = float((errors <= 2.0).sum() / len(errors) * 100)
    acc_3 = float((errors <= 3.0).sum() / len(errors) * 100)
    acc_5 = float((errors <= 5.0).sum() / len(errors) * 100)

    metrics = {
        "R2": round(float(r2), 6),
        "RMSE": round(rmse, 4),
        "MAE": round(float(mae), 4),
        "MAPE": round(mape, 4),
        "Explained_Variance": round(float(evs), 6),
        "Accuracy_2MPa": round(acc_2, 1),
        "Accuracy_3MPa": round(acc_3, 1),
        "Accuracy_5MPa": round(acc_5, 1),
    }
    return metrics


def _mean_absolute_percentage_error(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """Compute MAPE, handling zero values gracefully."""
    mask = y_true != 0
    if not mask.any():
        return 0.0
    return float(
        np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    )


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a trained model pipeline on test data.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted sklearn Pipeline.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True target values.
    model_name : str, optional
        Name for logging purposes.

    Returns
    -------
    dict
        Keys: model_name, metrics, predictions.
    """
    y_pred = pipeline.predict(X_test)
    metrics = compute_metrics(y_test.values, y_pred)

    if model_name:
        logger.info(
            "%s — R²=%.4f, RMSE=%.4f, MAE=%.4f, MAPE=%.2f%%",
            model_name, metrics["R2"], metrics["RMSE"],
            metrics["MAE"], metrics["MAPE"],
        )

    return {
        "model_name": model_name,
        "metrics": metrics,
        "predictions": y_pred,
    }


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def compare_models(
    trained_models: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    primary_metric: str = "R2",
) -> pd.DataFrame:
    """Evaluate and compare all trained models.

    Parameters
    ----------
    trained_models : dict
        Output from :func:`train_all_models`. Keys are model names,
        values contain 'pipeline' key with fitted Pipeline.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True test target values.
    primary_metric : str
        Metric used to rank models (default: 'R2').

    Returns
    -------
    pd.DataFrame
        Comparison table sorted by primary_metric (best first).
    """
    rows: List[Dict[str, Any]] = []

    for name, model_data in trained_models.items():
        if "error" in model_data:
            logger.warning("Skipping %s (training failed: %s)", name, model_data["error"])
            rows.append({
                "Model": name,
                "R2": None,
                "RMSE": None,
                "MAE": None,
                "MAPE": None,
                "CV_Mean_R2": None,
                "Status": "FAILED",
            })
            continue

        pipeline = model_data["pipeline"]
        eval_result = evaluate_model(pipeline, X_test, y_test, model_name=name)

        cv_mean = None
        if "cv_results" in model_data and model_data["cv_results"]:
            cv_mean = model_data["cv_results"].get("mean")

        row = {
            "Model": name,
            **eval_result["metrics"],
            "CV_Mean_R2": round(cv_mean, 6) if cv_mean is not None else None,
            "Status": "OK",
        }
        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    # Sort by primary metric (descending for R2, ascending for error metrics)
    ascending = primary_metric in ("RMSE", "MAE", "MAPE")
    valid_mask = comparison_df["Status"] == "OK"
    comparison_df = comparison_df.sort_values(
        primary_metric, ascending=ascending, na_position="last"
    ).reset_index(drop=True)

    logger.info("\nModel Comparison (sorted by %s):", primary_metric)
    logger.info("\n%s", comparison_df.to_string(index=False))

    return comparison_df


def get_best_model(
    trained_models: Dict[str, Dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    primary_metric: str = "R2",
) -> Dict[str, Any]:
    """Determine the best model based on test performance.

    Parameters
    ----------
    trained_models : dict
        Output from :func:`train_all_models`.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True test target values.
    primary_metric : str
        Metric to rank by.

    Returns
    -------
    dict
        Keys: model_name, pipeline, metrics, comparison_table.
    """
    comparison = compare_models(trained_models, X_test, y_test, primary_metric)

    # Get top row (already sorted)
    valid = comparison[comparison["Status"] == "OK"]
    if valid.empty:
        raise RuntimeError("No models trained successfully.")

    best_name = valid.iloc[0]["Model"]
    best_pipeline = trained_models[best_name]["pipeline"]

    # Capture all metric columns from the comparison table
    metric_cols = [c for c in valid.columns if c not in ("Model", "CV_Mean_R2", "Status")]
    best_metrics = {col: valid.iloc[0][col] for col in metric_cols if valid.iloc[0][col] is not None}

    logger.info(
        "\nBest model: %s (R²=%.4f, RMSE=%.4f)",
        best_name, best_metrics["R2"], best_metrics["RMSE"],
    )

    return {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "metrics": best_metrics,
        "comparison_table": comparison,
    }


def repeated_cv_comparison(
    pipelines: Dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    n_folds: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run repeated cross-validation to compare model stability.

    Parameters
    ----------
    pipelines : dict
        Dict mapping model names to sklearn Pipeline objects.
    X : pd.DataFrame
        Features.
    y : pd.Series
        Target.
    n_repeats : int
        Number of times to repeat cross-validation.
    n_folds : int
        Number of splits per cross-validation run.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Table with Model, Mean (R2), and Std (R2), sorted by Mean R2.
        Also contains `raw_scores` attribute dictionary mapping model names
        to arrays of 25 R2 scores.
    """
    from sklearn.model_selection import RepeatedKFold, cross_val_score

    cv = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=random_state)
    raw_scores = {}
    rows = []

    logger.info("Running repeated cross-validation comparison (%d repeats x %d folds)...", n_repeats, n_folds)

    for name, pipeline in pipelines.items():
        # Evaluate using R2 score
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="r2", n_jobs=-1)
        raw_scores[name] = scores
        rows.append({
            "Model": name,
            "Mean": float(np.mean(scores)),
            "Std": float(np.std(scores)),
        })

    result_df = pd.DataFrame(rows)
    result_df = result_df.sort_values("Mean", ascending=False).reset_index(drop=True)
    result_df.attrs["raw_scores"] = raw_scores
    return result_df


def pairwise_significance_matrix(
    raw_scores: Dict[str, np.ndarray],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Perform pairwise Wilcoxon signed-rank significance tests on CV scores.

    Parameters
    ----------
    raw_scores : dict
        Dict mapping model names to arrays of R2 scores.
    alpha : float
        Significance threshold (default 0.05).

    Returns
    -------
    pd.DataFrame
        Table of pairwise comparisons with p-values and significance.
    """
    from scipy.stats import wilcoxon

    models = list(raw_scores.keys())
    rows = []

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            scores1 = raw_scores[m1]
            scores2 = raw_scores[m2]

            diff = scores1 - scores2
            if np.all(diff == 0):
                p_val = 1.0
            else:
                try:
                    stat, p_val = wilcoxon(scores1, scores2)
                except Exception as e:
                    logger.warning("Wilcoxon test failed for %s vs %s: %s. Using p=1.0.", m1, m2, str(e))
                    p_val = 1.0

            rows.append({
                "Comparison": f"{m1} vs {m2}",
                "p_value": float(p_val),
                "Significant": bool(p_val < alpha),
            })

    return pd.DataFrame(rows)
