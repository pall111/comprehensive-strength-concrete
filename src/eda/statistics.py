"""
Descriptive statistics and summary tables for exploratory data analysis.

Functions produce structured DataFrames and dictionaries suitable for
inclusion in reports and publications.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def descriptive_statistics(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    percentiles: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Generate comprehensive descriptive statistics.

    Extends pandas `describe()` with additional metrics: skewness,
    kurtosis, coefficient of variation, and IQR.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    columns : list of str, optional
        Numeric columns to analyse. If *None*, all numeric columns.
    percentiles : list of float, optional
        Quantiles to include (default: [0.25, 0.50, 0.75]).

    Returns
    -------
    pd.DataFrame
        Summary statistics table (metrics as rows, columns as columns).
    """
    if columns is None:
        columns = df.select_dtypes(include=["number"]).columns.tolist()
    if not columns:
        logger.warning("No numeric columns found for descriptive statistics.")
        return pd.DataFrame()

    if percentiles is None:
        percentiles = [0.25, 0.50, 0.75]

    subset = df[columns]
    stats = subset.describe(percentiles=percentiles).T

    # Additional metrics
    stats["skewness"] = subset.skew()
    stats["kurtosis"] = subset.kurtosis()
    stats["cv"] = (subset.std() / subset.mean()) * 100  # coefficient of variation (%)
    stats["iqr"] = subset.quantile(0.75) - subset.quantile(0.25)
    stats["missing"] = subset.isna().sum()
    stats["missing_pct"] = (subset.isna().sum() / len(subset) * 100).round(2)

    # Round for readability
    stats = stats.round(4)

    logger.info("Descriptive statistics computed for %d columns.", len(columns))
    return stats


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a summary table of missing values by column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Table with columns: Column, Missing_Count, Missing_Percentage,
        Dtype. Sorted by Missing_Count descending.
    """
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)

    summary = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": missing_count.values,
        "Missing_Percentage": missing_pct.values,
        "Dtype": df.dtypes.values.astype(str),
    })
    summary = summary.sort_values("Missing_Count", ascending=False).reset_index(drop=True)

    total_missing = int(missing_count.sum())
    total_cells = df.size
    logger.info(
        "Missing value summary: %d/%d cells (%.2f%%).",
        total_missing,
        total_cells,
        (total_missing / total_cells * 100) if total_cells else 0,
    )
    return summary


def duplicate_summary(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Analyse duplicates in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    subset : list of str, optional
        Columns to check for duplicates. Defaults to all columns.

    Returns
    -------
    dict
        Keys: total_rows, duplicate_count, duplicate_percentage,
        unique_rows, duplicate_rows (DataFrame of duplicates).
    """
    dup_mask = df.duplicated(subset=subset, keep="first")
    n_dup = int(dup_mask.sum())
    dup_pct = round((n_dup / len(df) * 100), 2) if len(df) else 0.0

    result: Dict[str, Any] = {
        "total_rows": len(df),
        "duplicate_count": n_dup,
        "duplicate_percentage": dup_pct,
        "unique_rows": len(df) - n_dup,
        "duplicate_rows": df[dup_mask].copy(),
    }

    logger.info(
        "Duplicate summary: %d duplicates (%.2f%%) out of %d rows.",
        n_dup, dup_pct, len(df),
    )
    return result


def summary_table(
    df: pd.DataFrame,
    group_by: Optional[str] = None,
    value_col: Optional[str] = None,
    agg_funcs: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Generate a grouped summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    group_by : str, optional
        Column to group by. If *None*, returns overall summary.
    value_col : str, optional
        Numeric column to aggregate. If *None*, uses first numeric column.
    agg_funcs : list of str, optional
        Aggregation functions (default: ['count', 'mean', 'std', 'min', 'max']).

    Returns
    -------
    pd.DataFrame
        Aggregated summary table.
    """
    if agg_funcs is None:
        agg_funcs = ["count", "mean", "std", "min", "median", "max"]

    if value_col is None:
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) == 0:
            logger.warning("No numeric columns available for summary table.")
            return pd.DataFrame()
        value_col = numeric_cols[0]

    if group_by is None:
        result = df[value_col].agg(agg_funcs).to_frame(name=value_col)
    else:
        result = df.groupby(group_by)[value_col].agg(agg_funcs)

    if isinstance(result, pd.DataFrame):
        result = result.round(4)

    logger.info(
        "Summary table generated (group_by=%s, value=%s).",
        group_by, value_col,
    )
    return result
