"""
Permutation feature importance and numerical ranking utilities.

Provides model-agnostic feature importance based on permutation,
along with helper functions for ranking and tabulating results.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance

from src.explainability.config import (
    COLOR_BAR,
    COLOR_PRIMARY,
    DPI,
    EXPLAINABILITY_RC,
    FIGSIZE_IMPORTANCE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Permutation Importance computation
# ---------------------------------------------------------------------------


def compute_permutation_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 30,
    scoring: str = "r2",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation feature importance.

    Parameters
    ----------
    model : estimator
        Fitted model or sklearn Pipeline.
    X : pd.DataFrame
        Feature data.
    y : pd.Series
        Target values.
    n_repeats : int
        Number of times each feature is permuted.
    scoring : str
        Scoring metric (e.g., 'r2', 'neg_mean_squared_error').
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: Feature, Importance_Mean, Importance_Std.
        Sorted by Importance_Mean descending.
    """
    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std,
    }).sort_values("Importance_Mean", ascending=False).reset_index(drop=True)

    logger.info(
        "Permutation importance computed (%d repeats, scoring=%s).",
        n_repeats, scoring,
    )
    return importance_df


# ---------------------------------------------------------------------------
# Permutation Importance Plot
# ---------------------------------------------------------------------------


def plot_permutation_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 30,
    scoring: str = "r2",
    max_display: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    color: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a permutation feature importance bar plot.

    Parameters
    ----------
    model : estimator
        Fitted model or Pipeline.
    X : pd.DataFrame
        Feature data.
    y : pd.Series
        Target values.
    n_repeats : int
        Permutation repeats.
    scoring : str
        Scoring metric.
    max_display : int, optional
        Maximum features to display.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    color : str, optional
        Bar color.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if figsize is None:
        figsize = FIGSIZE_IMPORTANCE
    if color is None:
        color = COLOR_BAR
    if title is None:
        title = "Permutation Feature Importance"

    importance_df = compute_permutation_importance(
        model, X, y, n_repeats=n_repeats, scoring=scoring,
    )

    if max_display is not None:
        importance_df = importance_df.head(max_display)

    fig, ax = plt.subplots(figsize=figsize)

    y_pos = range(len(importance_df))
    ax.barh(
        y_pos,
        importance_df["Importance_Mean"],
        xerr=importance_df["Importance_Std"],
        color=color,
        edgecolor="white",
        linewidth=0.8,
        alpha=0.85,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df["Feature"])
    ax.invert_yaxis()
    ax.set_xlabel(f"Importance ({scoring})", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)

    if output_path:
        _save(fig, output_path)

    logger.info("Permutation importance plot generated.")
    return fig


# ---------------------------------------------------------------------------
# Helper: Combined importance ranking
# ---------------------------------------------------------------------------


def combined_feature_ranking(
    shap_importance: Optional[pd.DataFrame] = None,
    permutation_importance_df: Optional[pd.DataFrame] = None,
    model_feature_importance: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Combine multiple importance methods into a unified ranking.

    Parameters
    ----------
    shap_importance : pd.DataFrame, optional
        Output from :func:`shap_feature_importance` (cols: Feature, Mean_Abs_SHAP).
    permutation_importance_df : pd.DataFrame, optional
        Output from :func:`compute_permutation_importance`
        (cols: Feature, Importance_Mean).
    model_feature_importance : dict, optional
        Built-in model feature importances {feature: importance}.

    Returns
    -------
    pd.DataFrame
        Unified ranking table with normalized scores (0-1) and
        average rank across methods.
    """
    rankings: List[pd.DataFrame] = []

    if shap_importance is not None:
        df = shap_importance[["Feature", "Mean_Abs_SHAP"]].copy()
        df["SHAP_Rank"] = df["Mean_Abs_SHAP"].rank(ascending=False).astype(int)
        df["SHAP_Normalized"] = _normalize(df["Mean_Abs_SHAP"])
        rankings.append(df.set_index("Feature"))

    if permutation_importance_df is not None:
        df = permutation_importance_df[["Feature", "Importance_Mean"]].copy()
        df["Permutation_Rank"] = df["Importance_Mean"].rank(ascending=False).astype(int)
        df["Permutation_Normalized"] = _normalize(df["Importance_Mean"])
        rankings.append(df.set_index("Feature"))

    if model_feature_importance is not None:
        df = pd.DataFrame(
            list(model_feature_importance.items()),
            columns=["Feature", "Model_Importance"],
        )
        df["Model_Rank"] = df["Model_Importance"].rank(ascending=False).astype(int)
        df["Model_Normalized"] = _normalize(df["Model_Importance"])
        rankings.append(df.set_index("Feature"))

    if not rankings:
        return pd.DataFrame()

    # Merge all rankings
    combined = rankings[0]
    for r in rankings[1:]:
        combined = combined.join(r, how="outer")

    # Compute average rank
    rank_cols = [c for c in combined.columns if c.endswith("_Rank")]
    if rank_cols:
        combined["Avg_Rank"] = combined[rank_cols].mean(axis=1)
        combined = combined.sort_values("Avg_Rank")

    combined = combined.reset_index()
    logger.info("Combined feature ranking computed (%d methods).", len(rankings))
    return combined


def get_model_feature_importance(model: Any, feature_names: List[str]) -> Dict[str, float]:
    """Extract built-in feature importance from a tree-based model.

    Parameters
    ----------
    model : estimator
        Fitted model or Pipeline.
    feature_names : list of str
        Feature names.

    Returns
    -------
    dict
        Mapping of feature name to importance value.

    Raises
    ------
    AttributeError
        If model has no feature_importances_ attribute.
    """
    from sklearn.pipeline import Pipeline

    estimator = model
    if isinstance(model, Pipeline):
        if "model" in model.named_steps:
            estimator = model.named_steps["model"]
        else:
            estimator = model.steps[-1][1]

    if not hasattr(estimator, "feature_importances_"):
        raise AttributeError(
            f"{type(estimator).__name__} does not have feature_importances_."
        )

    importances = estimator.feature_importances_
    result = dict(zip(feature_names, importances))

    logger.info("Model feature importances extracted.")
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a series to [0, 1]."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(np.ones(len(series)), index=series.index)
    return (series - min_val) / (max_val - min_val)


def _save(fig: Figure, filepath: Union[str, Path]) -> None:
    """Save figure to disk."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=DPI, bbox_inches="tight")
    logger.info("Figure saved: %s", filepath)
