"""
Relationship visualization functions for exploratory data analysis.

Generates publication-quality scatter plots, pair plots, and correlation
heatmaps. Each function returns a matplotlib Figure and optionally saves
to disk.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src.eda.config import (
    CMAP_HEATMAP,
    COLOR_PRIMARY,
    FIGSIZE_HEATMAP,
    FIGSIZE_PAIRPLOT,
    FIGSIZE_SINGLE,
    FONT_ANNOTATION,
    PALETTE,
)
from src.eda.utils import apply_publication_style, format_axis, save_figure

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scatter Plot
# ---------------------------------------------------------------------------


def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str] = None,
    size: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    alpha: float = 0.7,
    add_trendline: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality scatter plot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    x : str
        Column for x-axis.
    y : str
        Column for y-axis.
    hue : str, optional
        Categorical column for color encoding.
    size : str, optional
        Numeric column for marker size encoding.
    title : str, optional
        Plot title. Defaults to '{y} vs {x}'.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    alpha : float
        Marker transparency.
    add_trendline : bool
        Whether to overlay a linear regression trendline.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib Figure object.
    """
    apply_publication_style()

    if figsize is None:
        figsize = FIGSIZE_SINGLE
    if title is None:
        title = f"{y} vs {x}"
    if xlabel is None:
        xlabel = x
    if ylabel is None:
        ylabel = y

    fig, ax = plt.subplots(figsize=figsize)

    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        size=size,
        alpha=alpha,
        palette=PALETTE if hue else None,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )

    if add_trendline:
        _add_trendline(ax, df[x].dropna(), df[y].dropna())

    format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)

    # Move legend outside if hue is used
    if hue:
        ax.legend(
            title=hue,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            framealpha=0.9,
        )

    if output_path:
        save_figure(fig, output_path)

    logger.info("Scatter plot created: %s vs %s (hue=%s).", y, x, hue)
    return fig


# ---------------------------------------------------------------------------
# Pairplot
# ---------------------------------------------------------------------------


def plot_pairplot(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    hue: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality pair plot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Numeric columns to include. Defaults to all numeric columns.
    hue : str, optional
        Categorical column for color encoding.
    title : str, optional
        Super-title for the pair plot.
    figsize : tuple, optional
        Figure dimensions (controls height of seaborn PairGrid).
    output_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib Figure object (from the seaborn PairGrid).
    """
    apply_publication_style()

    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns.tolist()

    subset = df[columns + ([hue] if hue and hue not in columns else [])].copy()

    height = 2.5
    if figsize:
        height = figsize[1] / max(len(columns), 1)

    grid = sns.pairplot(
        subset,
        hue=hue,
        palette=PALETTE if hue else None,
        diag_kind="kde",
        plot_kws={"alpha": 0.6, "edgecolor": "white", "linewidth": 0.3},
        diag_kws={"linewidth": 1.5},
        height=height,
    )

    if title:
        grid.figure.suptitle(title, y=1.02, fontsize=14)

    fig = grid.figure

    if output_path:
        save_figure(fig, output_path)

    logger.info("Pair plot created with %d columns (hue=%s).", len(columns), hue)
    return fig


# ---------------------------------------------------------------------------
# Correlation Heatmap
# ---------------------------------------------------------------------------


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    title: Optional[str] = None,
    annot: bool = True,
    mask_upper: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality correlation heatmap.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Numeric columns to include. Defaults to all numeric columns.
    method : str
        Correlation method: 'pearson', 'spearman', or 'kendall'.
    title : str, optional
        Plot title. Defaults to '{method} Correlation Matrix'.
    annot : bool
        Whether to annotate cells with correlation values.
    mask_upper : bool
        Whether to mask the upper triangle for cleaner display.
    figsize : tuple, optional
        Figure dimensions.
    output_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib Figure object.
    """
    apply_publication_style()

    if figsize is None:
        figsize = FIGSIZE_HEATMAP
    if title is None:
        title = f"{method.capitalize()} Correlation Matrix"

    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns.tolist()

    corr = df[columns].corr(method=method)

    # Mask upper triangle
    mask = None
    if mask_upper:
        mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        corr,
        mask=mask,
        annot=annot,
        fmt=".2f",
        cmap=CMAP_HEATMAP,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
        annot_kws={"size": FONT_ANNOTATION},
        ax=ax,
    )

    format_axis(ax, title=title)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    if output_path:
        save_figure(fig, output_path)

    logger.info(
        "Correlation heatmap created (%s method, %d variables).",
        method, len(columns),
    )
    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _add_trendline(ax, x_data: pd.Series, y_data: pd.Series) -> None:
    """Overlay a linear regression trendline on a scatter plot."""
    # Align indices
    combined = pd.concat([x_data, y_data], axis=1).dropna()
    if len(combined) < 2:
        return

    x_vals = combined.iloc[:, 0].values
    y_vals = combined.iloc[:, 1].values

    coeffs = np.polyfit(x_vals, y_vals, 1)
    poly = np.poly1d(coeffs)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)

    ax.plot(
        x_line,
        poly(x_line),
        color=COLOR_PRIMARY,
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        label=f"Trend (slope={coeffs[0]:.3f})",
    )
    ax.legend(framealpha=0.9)
