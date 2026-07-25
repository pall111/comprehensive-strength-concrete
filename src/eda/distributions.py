"""
Distribution visualization functions for exploratory data analysis.

Generates publication-quality histograms, KDE plots, boxplots, and
violin plots. Each function returns a matplotlib Figure and optionally
saves to disk.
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
    COLOR_FILL,
    COLOR_PRIMARY,
    FIGSIZE_SINGLE,
    FIGSIZE_WIDE,
    PALETTE,
)
from src.eda.utils import apply_publication_style, format_axis, save_figure

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def plot_histogram(
    df: pd.DataFrame,
    column: str,
    bins: Union[int, str] = "auto",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    color: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality histogram.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Column name to plot.
    bins : int or str
        Number of bins or binning strategy (default: 'auto').
    title : str, optional
        Plot title. Defaults to 'Distribution of {column}'.
    xlabel : str, optional
        X-axis label. Defaults to column name.
    ylabel : str, optional
        Y-axis label. Defaults to 'Frequency'.
    color : str, optional
        Bar fill color.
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
    if color is None:
        color = COLOR_FILL
    if title is None:
        title = f"Distribution of {column}"
    if xlabel is None:
        xlabel = column
    if ylabel is None:
        ylabel = "Frequency"

    fig, ax = plt.subplots(figsize=figsize)

    data = df[column].dropna()
    ax.hist(
        data,
        bins=bins,
        color=color,
        edgecolor="white",
        linewidth=0.8,
        alpha=0.85,
    )

    # Add mean and median lines
    mean_val = data.mean()
    median_val = data.median()
    ax.axvline(mean_val, color=COLOR_PRIMARY, linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#E74C3C", linestyle="-.", linewidth=1.5, label=f"Median: {median_val:.2f}")
    ax.legend(framealpha=0.9)

    format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)

    if output_path:
        save_figure(fig, output_path)

    logger.info("Histogram created for '%s'.", column)
    return fig


# ---------------------------------------------------------------------------
# KDE Plot
# ---------------------------------------------------------------------------


def plot_kde(
    df: pd.DataFrame,
    column: str,
    hue: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    fill: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality kernel density estimation plot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Numeric column to plot.
    hue : str, optional
        Categorical column for grouped densities.
    title : str, optional
        Plot title. Defaults to 'Density of {column}'.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    fill : bool
        Whether to fill the area under the curve.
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
        title = f"Density of {column}"
    if xlabel is None:
        xlabel = column
    if ylabel is None:
        ylabel = "Density"

    fig, ax = plt.subplots(figsize=figsize)

    sns.kdeplot(
        data=df,
        x=column,
        hue=hue,
        fill=fill,
        alpha=0.4,
        linewidth=1.8,
        palette=PALETTE if hue else None,
        ax=ax,
    )

    format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)

    if output_path:
        save_figure(fig, output_path)

    logger.info("KDE plot created for '%s' (hue=%s).", column, hue)
    return fig


# ---------------------------------------------------------------------------
# Boxplot
# ---------------------------------------------------------------------------


def plot_boxplot(
    df: pd.DataFrame,
    column: str,
    group_by: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    orient: str = "v",
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality boxplot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Numeric column to plot.
    group_by : str, optional
        Categorical column for grouping boxes.
    title : str, optional
        Plot title.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    orient : str
        Orientation: 'v' (vertical) or 'h' (horizontal).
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
        figsize = FIGSIZE_WIDE if group_by else FIGSIZE_SINGLE
    if title is None:
        title = f"Boxplot of {column}" + (f" by {group_by}" if group_by else "")
    if ylabel is None:
        ylabel = column

    fig, ax = plt.subplots(figsize=figsize)

    plot_kwargs = {
        "data": df,
        "linewidth": 1.2,
        "flierprops": {"marker": "o", "markersize": 4, "alpha": 0.6},
        "ax": ax,
    }

    if orient == "v":
        plot_kwargs["x"] = group_by
        plot_kwargs["y"] = column
    else:
        plot_kwargs["x"] = column
        plot_kwargs["y"] = group_by

    if group_by:
        plot_kwargs["hue"] = group_by
        plot_kwargs["palette"] = PALETTE
        plot_kwargs["legend"] = False

    sns.boxplot(**plot_kwargs)

    format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    if group_by and orient == "v":
        ax.tick_params(axis="x", rotation=45)

    if output_path:
        save_figure(fig, output_path)

    logger.info("Boxplot created for '%s' (group=%s).", column, group_by)
    return fig


# ---------------------------------------------------------------------------
# Violin Plot
# ---------------------------------------------------------------------------


def plot_violin(
    df: pd.DataFrame,
    column: str,
    group_by: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    inner: str = "quartile",
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Create a publication-quality violin plot.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str
        Numeric column to plot.
    group_by : str, optional
        Categorical column for grouping.
    title : str, optional
        Plot title.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    inner : str
        Inner annotation style ('quartile', 'box', 'point', None).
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
        figsize = FIGSIZE_WIDE if group_by else FIGSIZE_SINGLE
    if title is None:
        title = f"Violin Plot of {column}" + (f" by {group_by}" if group_by else "")
    if ylabel is None:
        ylabel = column

    fig, ax = plt.subplots(figsize=figsize)

    violin_kwargs = {
        "data": df,
        "x": group_by,
        "y": column,
        "inner": inner,
        "linewidth": 1.2,
        "ax": ax,
    }
    if group_by:
        violin_kwargs["hue"] = group_by
        violin_kwargs["palette"] = PALETTE
        violin_kwargs["legend"] = False

    sns.violinplot(**violin_kwargs)

    format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    if group_by:
        ax.tick_params(axis="x", rotation=45)

    if output_path:
        save_figure(fig, output_path)

    logger.info("Violin plot created for '%s' (group=%s).", column, group_by)
    return fig
