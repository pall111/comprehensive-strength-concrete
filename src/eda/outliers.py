"""
Outlier detection using the Interquartile Range (IQR) method.

Provides functions to identify, summarize, and visualize outliers
in numeric columns suitable for research reporting.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.eda.config import (
    COLOR_FILL,
    COLOR_OUTLIER,
    COLOR_PRIMARY,
    FIGSIZE_WIDE,
)
from src.eda.utils import apply_publication_style, format_axis, save_figure

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    factor: float = 1.5,
) -> Dict[str, Dict]:
    """Detect outliers using the IQR method.

    For each column, values below Q1 - factor*IQR or above
    Q3 + factor*IQR are flagged as outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Numeric columns to analyse. Defaults to all numeric columns.
    factor : float
        IQR multiplier (default: 1.5 for standard outliers;
        use 3.0 for extreme outliers).

    Returns
    -------
    dict
        Mapping of column name → dict with keys:
        - q1, q3, iqr: quartile statistics
        - lower_bound, upper_bound: outlier thresholds
        - outlier_count: number of outliers
        - outlier_percentage: percentage of outliers
        - outlier_indices: list of row indices
        - outlier_values: Series of outlier values
    """
    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns.tolist()

    results: Dict[str, Dict] = {}

    for col in columns:
        data = df[col].dropna()
        q1 = float(data.quantile(0.25))
        q3 = float(data.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        outlier_mask = (df[col] < lower) | (df[col] > upper)
        outlier_indices = df.index[outlier_mask].tolist()
        outlier_count = len(outlier_indices)
        outlier_pct = round((outlier_count / len(data) * 100), 2) if len(data) else 0.0

        results[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_pct,
            "outlier_indices": outlier_indices,
            "outlier_values": df.loc[outlier_indices, col],
        }

        logger.info(
            "Column '%s': %d outliers (%.2f%%) [bounds: %.2f, %.2f]",
            col, outlier_count, outlier_pct, lower, upper,
        )

    return results


def outlier_summary_table(
    outlier_results: Dict[str, Dict],
) -> pd.DataFrame:
    """Convert outlier detection results into a summary DataFrame.

    Parameters
    ----------
    outlier_results : dict
        Output from :func:`detect_outliers_iqr`.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per column analysed.
    """
    rows = []
    for col, info in outlier_results.items():
        rows.append({
            "Column": col,
            "Q1": info["q1"],
            "Q3": info["q3"],
            "IQR": info["iqr"],
            "Lower_Bound": info["lower_bound"],
            "Upper_Bound": info["upper_bound"],
            "Outlier_Count": info["outlier_count"],
            "Outlier_Percentage": info["outlier_percentage"],
        })

    summary = pd.DataFrame(rows)
    logger.info("Outlier summary table created for %d columns.", len(rows))
    return summary


def plot_outlier_boxplot(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    factor: float = 1.5,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Visualize outliers across multiple columns using boxplots.

    Outlier points are highlighted in a distinct color for clarity.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Numeric columns to display. Defaults to all numeric.
    factor : float
        IQR factor for whisker extent.
    title : str, optional
        Plot title.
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

    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns.tolist()
    if figsize is None:
        figsize = (max(8, len(columns) * 2), 6)
    if title is None:
        title = "Outlier Detection (IQR Method)"

    fig, ax = plt.subplots(figsize=figsize)

    bp = ax.boxplot(
        [df[col].dropna().values for col in columns],
        whis=factor,
        patch_artist=True,
        flierprops={
            "marker": "o",
            "markerfacecolor": COLOR_OUTLIER,
            "markeredgecolor": COLOR_OUTLIER,
            "markersize": 5,
            "alpha": 0.7,
        },
        medianprops={"color": COLOR_PRIMARY, "linewidth": 1.5},
        boxprops={"linewidth": 1.2},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )

    # Fill boxes with light color
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_FILL)
        patch.set_alpha(0.4)

    ax.set_xticks(range(1, len(columns) + 1))
    ax.set_xticklabels(columns)

    format_axis(ax, title=title, ylabel="Value")
    ax.tick_params(axis="x", rotation=30)

    if output_path:
        save_figure(fig, output_path)

    logger.info("Outlier boxplot created for %d columns.", len(columns))
    return fig
