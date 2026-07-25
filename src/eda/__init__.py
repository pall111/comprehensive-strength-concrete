"""
Exploratory Data Analysis (EDA) package.

Provides reusable, publication-quality visualization and statistical
summary functions for concrete mix design datasets and beyond.
"""

from src.eda.distributions import (
    plot_boxplot,
    plot_histogram,
    plot_kde,
    plot_violin,
)
from src.eda.outliers import (
    detect_outliers_iqr,
    outlier_summary_table,
    plot_outlier_boxplot,
)
from src.eda.relationships import (
    plot_correlation_heatmap,
    plot_pairplot,
    plot_scatter,
)
from src.eda.statistics import (
    descriptive_statistics,
    duplicate_summary,
    missing_value_summary,
    summary_table,
)
from src.eda.utils import apply_publication_style, save_figure

__all__ = [
    # Statistics
    "descriptive_statistics",
    "missing_value_summary",
    "duplicate_summary",
    "summary_table",
    # Distributions
    "plot_histogram",
    "plot_kde",
    "plot_boxplot",
    "plot_violin",
    # Relationships
    "plot_scatter",
    "plot_pairplot",
    "plot_correlation_heatmap",
    # Outliers
    "detect_outliers_iqr",
    "outlier_summary_table",
    "plot_outlier_boxplot",
    # Utilities
    "apply_publication_style",
    "save_figure",
]
