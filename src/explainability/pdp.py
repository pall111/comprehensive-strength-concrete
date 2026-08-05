"""
Partial Dependence Plot (PDP) and Individual Conditional Expectation (ICE).

Provides publication-quality visualizations showing the marginal effect
of features on predictions for tree-based regression models.
"""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

from src.explainability.config import (
    COLOR_ICE_LINE,
    COLOR_PDP_LINE,
    COLOR_PRIMARY,
    DPI,
    EXPLAINABILITY_RC,
    FIGSIZE_ICE,
    FIGSIZE_PDP,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Partial Dependence Plot
# ---------------------------------------------------------------------------


def plot_pdp(
    model: Any,
    X: pd.DataFrame,
    features: Union[str, List[str]],
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    grid_resolution: int = 50,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a Partial Dependence Plot.

    Parameters
    ----------
    model : estimator
        Fitted model or sklearn Pipeline.
    X : pd.DataFrame
        Feature data used for computing PDP.
    features : str or list of str
        Feature(s) to plot. Pass a list of two features for a 2D PDP.
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    grid_resolution : int
        Number of grid points for evaluating partial dependence.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)
    X = X.copy().astype(float)

    if isinstance(features, str):
        features = [features]
    if figsize is None:
        figsize = FIGSIZE_PDP
    if title is None:
        if len(features) == 1:
            title = f"Partial Dependence: {features[0]}"
        else:
            title = f"Partial Dependence: {features[0]} × {features[1]}"

    fig, ax = plt.subplots(figsize=figsize)

    # Compute partial dependence
    feature_indices = [list(X.columns).index(f) for f in features]

    if len(features) == 1:
        pd_result = partial_dependence(
            model, X, features=feature_indices,
            grid_resolution=grid_resolution, kind="average",
        )
        grid_values = pd_result["grid_values"][0]
        avg_predictions = pd_result["average"][0]

        ax.plot(
            grid_values, avg_predictions,
            color=COLOR_PDP_LINE, linewidth=2.5, label="PDP",
        )
        ax.set_xlabel(features[0], fontsize=11)
        ax.set_ylabel("Partial Dependence", fontsize=11)
        ax.legend(framealpha=0.9)

    else:
        # 2D PDP using sklearn's display
        display = PartialDependenceDisplay.from_estimator(
            model, X, features=[tuple(feature_indices)],
            grid_resolution=grid_resolution, ax=ax,
        )

    ax.set_title(title, fontsize=13, pad=12)

    if output_path:
        _save(fig, output_path)

    logger.info("PDP generated for features: %s", features)
    return fig


# ---------------------------------------------------------------------------
# Individual Conditional Expectation (ICE)
# ---------------------------------------------------------------------------


def plot_ice(
    model: Any,
    X: pd.DataFrame,
    feature: str,
    n_samples: Optional[int] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    grid_resolution: int = 50,
    centered: bool = False,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate an Individual Conditional Expectation (ICE) plot.

    Shows individual prediction curves for each sample overlaid with
    the average partial dependence.

    Parameters
    ----------
    model : estimator
        Fitted model or sklearn Pipeline.
    X : pd.DataFrame
        Feature data.
    feature : str
        Feature to plot on the x-axis.
    n_samples : int, optional
        Number of samples to include (default: all, max 300).
    title : str, optional
        Plot title.
    figsize : tuple, optional
        Figure dimensions.
    grid_resolution : int
        Grid points for evaluation.
    centered : bool
        Whether to center ICE curves at zero (c-ICE).
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)
    X = X.copy().astype(float)

    if figsize is None:
        figsize = FIGSIZE_ICE
    if title is None:
        prefix = "Centered " if centered else ""
        title = f"{prefix}ICE Plot: {feature}"

    # Subsample for performance
    if n_samples is None:
        n_samples = min(300, len(X))
    X_sub = X.sample(n=min(n_samples, len(X)), random_state=42)

    feature_idx = list(X.columns).index(feature)

    # Compute individual predictions
    pd_result = partial_dependence(
        model, X_sub, features=[feature_idx],
        grid_resolution=grid_resolution, kind="individual",
    )
    grid_values = pd_result["grid_values"][0]
    individual = pd_result["individual"][0]  # shape: (n_samples, n_grid_points)

    if centered:
        individual = individual - individual[:, [0]]

    fig, ax = plt.subplots(figsize=figsize)

    # Plot individual ICE curves
    for i in range(individual.shape[0]):
        ax.plot(
            grid_values, individual[i],
            color=COLOR_ICE_LINE, alpha=0.3, linewidth=0.6,
        )

    # Overlay average (PDP)
    avg = individual.mean(axis=0)
    ax.plot(
        grid_values, avg,
        color=COLOR_PDP_LINE, linewidth=2.5, label="Average (PDP)",
    )

    ax.set_xlabel(feature, fontsize=11)
    ylabel = "Centered Prediction" if centered else "Prediction"
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(framealpha=0.9)

    if output_path:
        _save(fig, output_path)

    logger.info("ICE plot generated for '%s' (%d samples).", feature, n_samples)
    return fig


# ---------------------------------------------------------------------------
# Multi-feature PDP grid
# ---------------------------------------------------------------------------


def plot_pdp_grid(
    model: Any,
    X: pd.DataFrame,
    features: Optional[List[str]] = None,
    title: Optional[str] = None,
    grid_resolution: int = 50,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Generate a grid of PDP plots for multiple features.

    Parameters
    ----------
    model : estimator
        Fitted model or Pipeline.
    X : pd.DataFrame
        Feature data.
    features : list of str, optional
        Features to plot. Defaults to all columns.
    title : str, optional
        Super title.
    grid_resolution : int
        Grid resolution.
    output_path : str or Path, optional
        Path to save figure.

    Returns
    -------
    Figure
        Matplotlib Figure.
    """
    plt.rcParams.update(EXPLAINABILITY_RC)
    X = X.copy().astype(float)

    if features is None:
        features = list(X.columns)
    if title is None:
        title = "Partial Dependence Plots"

    n_features = len(features)
    ncols = min(3, n_features)
    nrows = (n_features + ncols - 1) // ncols

    fig_width = ncols * 4.5
    fig_height = nrows * 3.5

    feature_indices = [list(X.columns).index(f) for f in features]

    display = PartialDependenceDisplay.from_estimator(
        model, X, features=feature_indices,
        grid_resolution=grid_resolution,
        n_cols=ncols,
    )
    fig = display.figure_
    fig.set_size_inches(fig_width, fig_height)
    fig.suptitle(title, fontsize=14, y=1.02)

    if output_path:
        _save(fig, output_path)

    logger.info("PDP grid generated for %d features.", n_features)
    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _save(fig: Figure, filepath: Union[str, Path]) -> None:
    """Save figure to disk."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=DPI, bbox_inches="tight")
    logger.info("Figure saved: %s", filepath)
