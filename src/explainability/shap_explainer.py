"""
SHAP-based model explainability for tree-based regressors.

Provides functions to compute SHAP values and generate publication-quality
summary, beeswarm, bar, dependence, and interaction plots.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

from src.explainability.config import (
    COLOR_PRIMARY,
    CMAP_SHAP,
    DPI,
    EXPLAINABILITY_RC,
    FIGSIZE_BAR,
    FIGSIZE_DEPENDENCE,
    FIGSIZE_INTERACTION,
    FIGSIZE_SUMMARY,
    SHAP_MAX_DISPLAY,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SHAP value computation
# ---------------------------------------------------------------------------


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    check_additivity: bool = False,
) -> shap.Explanation:
    """Compute SHAP values for a tree-based model.

    Supports Random Forest, XGBoost, CatBoost, and LightGBM. Uses
    TreeExplainer for efficient exact computation.

    Parameters
    ----------
    model : estimator
        A fitted tree-based model (or sklearn Pipeline with a 'model' step).
    X : pd.DataFrame
        Feature data to explain.
    feature_names : list of str, optional
        Feature names. Defaults to X.columns.
    check_additivity : bool
        Whether to check SHAP additivity (can be slow).

    Returns
    -------
    shap.Explanation
        SHAP explanation object with .values, .base_values, .data.
    """
    # Extract the actual model from a pipeline if needed
    estimator = _extract_estimator(model)

    if feature_names is None:
        feature_names = list(X.columns)

    # Transform X if model is a pipeline with preprocessing
    X_transformed = _transform_features(model, X)

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer(X_transformed, check_additivity=check_additivity)

    # Assign feature names
    shap_values.feature_names = feature_names

    logger.info(
        "SHAP values computed for %d samples × %d features.",
        X_transformed.shape[0],
        X_transformed.shape[1],
    )
    return shap_values


def shap_feature_importance(
    shap_values: shap.Explanation,
) -> pd.DataFrame:
    """Compute numerical feature importance from SHAP values.

    Importance = mean(|SHAP value|) for each feature.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output from :func:`compute_shap_values`.

    Returns
    -------
    pd.DataFrame
        Columns: Feature, Mean_Abs_SHAP. Sorted descending.
    """
    vals = np.abs(shap_values.values)
    mean_abs = vals.mean(axis=0)

    importance = pd.DataFrame({
        "Feature": shap_values.feature_names,
        "Mean_Abs_SHAP": mean_abs,
    }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    logger.info("SHAP feature importance computed.")
    return importance


# ---------------------------------------------------------------------------
# SHAP Summary Plot
# ---------------------------------------------------------------------------


def plot_shap_summary(
    shap_values: shap.Explanation,
    max_display: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a SHAP summary dot plot (beeswarm-style).

    Parameters
    ----------
    shap_values : shap.Explanation
        Output from :func:`compute_shap_values`.
    max_display : int, optional
        Number of top features to display.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if max_display is None:
        max_display = SHAP_MAX_DISPLAY
    if title is None:
        title = "SHAP Summary Plot"
    if figsize is None:
        figsize = FIGSIZE_SUMMARY

    fig, ax = plt.subplots(figsize=figsize)
    shap.summary_plot(
        shap_values.values,
        features=shap_values.data,
        feature_names=shap_values.feature_names,
        max_display=max_display,
        show=False,
        plot_type="dot",
    )
    plt.title(title, fontsize=13, pad=12)

    fig = plt.gcf()
    if output_path:
        _save(fig, output_path)

    logger.info("SHAP summary plot generated.")
    return fig


# ---------------------------------------------------------------------------
# SHAP Beeswarm Plot
# ---------------------------------------------------------------------------


def plot_shap_beeswarm(
    shap_values: shap.Explanation,
    max_display: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a SHAP beeswarm plot.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output from :func:`compute_shap_values`.
    max_display : int, optional
        Number of features to display.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if max_display is None:
        max_display = SHAP_MAX_DISPLAY
    if title is None:
        title = "SHAP Beeswarm Plot"
    if figsize is None:
        figsize = FIGSIZE_SUMMARY

    fig, ax = plt.subplots(figsize=figsize)
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.title(title, fontsize=13, pad=12)

    fig = plt.gcf()
    if output_path:
        _save(fig, output_path)

    logger.info("SHAP beeswarm plot generated.")
    return fig


# ---------------------------------------------------------------------------
# SHAP Bar Plot
# ---------------------------------------------------------------------------


def plot_shap_bar(
    shap_values: shap.Explanation,
    max_display: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a SHAP bar plot (mean |SHAP| per feature).

    Parameters
    ----------
    shap_values : shap.Explanation
        Output from :func:`compute_shap_values`.
    max_display : int, optional
        Number of features to show.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if max_display is None:
        max_display = SHAP_MAX_DISPLAY
    if title is None:
        title = "SHAP Feature Importance (Bar)"
    if figsize is None:
        figsize = FIGSIZE_BAR

    fig, ax = plt.subplots(figsize=figsize)
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title(title, fontsize=13, pad=12)

    fig = plt.gcf()
    if output_path:
        _save(fig, output_path)

    logger.info("SHAP bar plot generated.")
    return fig


# ---------------------------------------------------------------------------
# SHAP Dependence Plot
# ---------------------------------------------------------------------------


def plot_shap_dependence(
    shap_values: shap.Explanation,
    feature: str,
    interaction_feature: Optional[str] = "auto",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a SHAP dependence plot for a single feature.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output from :func:`compute_shap_values`.
    feature : str
        Feature name for the x-axis.
    interaction_feature : str or None
        Feature used for coloring. 'auto' picks the strongest
        interaction. None disables coloring.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if title is None:
        title = f"SHAP Dependence: {feature}"
    if figsize is None:
        figsize = FIGSIZE_DEPENDENCE

    fig, ax = plt.subplots(figsize=figsize)

    # Find feature index
    feat_idx = shap_values.feature_names.index(feature)

    interaction_idx = interaction_feature
    if interaction_feature is not None and interaction_feature != "auto":
        interaction_idx = shap_values.feature_names.index(interaction_feature)

    shap.dependence_plot(
        feat_idx,
        shap_values.values,
        features=shap_values.data,
        feature_names=shap_values.feature_names,
        interaction_index=interaction_idx,
        ax=ax,
        show=False,
    )
    ax.set_title(title, fontsize=13, pad=12)

    if output_path:
        _save(fig, output_path)

    logger.info("SHAP dependence plot generated for '%s'.", feature)
    return fig


# ---------------------------------------------------------------------------
# SHAP Interaction Plot
# ---------------------------------------------------------------------------


def plot_shap_interaction(
    model: Any,
    X: pd.DataFrame,
    feature_a: str,
    feature_b: str,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a SHAP interaction plot between two features.

    Parameters
    ----------
    model : estimator
        Fitted tree-based model or pipeline.
    X : pd.DataFrame
        Feature data.
    feature_a : str
        First feature.
    feature_b : str
        Second feature.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)

    if title is None:
        title = f"SHAP Interaction: {feature_a} × {feature_b}"
    if figsize is None:
        figsize = FIGSIZE_INTERACTION

    estimator = _extract_estimator(model)
    X_transformed = _transform_features(model, X)

    explainer = shap.TreeExplainer(estimator)
    shap_interaction = explainer.shap_interaction_values(X_transformed)

    feature_names = list(X.columns)
    idx_a = feature_names.index(feature_a)
    idx_b = feature_names.index(feature_b)

    fig, ax = plt.subplots(figsize=figsize)
    scatter = ax.scatter(
        X_transformed[:, idx_a] if hasattr(X_transformed, "__getitem__") else X[feature_a].values,
        shap_interaction[:, idx_a, idx_b],
        c=X_transformed[:, idx_b] if hasattr(X_transformed, "__getitem__") else X[feature_b].values,
        cmap=CMAP_SHAP,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.3,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(feature_b, fontsize=11)

    ax.set_xlabel(feature_a, fontsize=11)
    ax.set_ylabel(f"SHAP interaction ({feature_a} × {feature_b})", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)

    if output_path:
        _save(fig, output_path)

    logger.info("SHAP interaction plot generated: %s × %s.", feature_a, feature_b)
    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_estimator(model: Any) -> Any:
    """Extract the underlying estimator from an sklearn Pipeline."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        # Try named step 'model' (our convention)
        if "model" in model.named_steps:
            return model.named_steps["model"]
        # Fall back to last step
        return model.steps[-1][1]
    return model


def _transform_features(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Apply preprocessing from a pipeline, or return raw values."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        # Transform using all steps except the final estimator
        preprocessor_steps = model[:-1]
        if hasattr(preprocessor_steps, "transform"):
            return preprocessor_steps.transform(X)
    return X.values if hasattr(X, "values") else np.asarray(X)


def _save(fig: Figure, filepath: Union[str, Path]) -> None:
    """Save figure to disk."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=DPI, bbox_inches="tight")
    logger.info("Figure saved: %s", filepath)
