"""
Data validation utilities for the concrete mix preprocessing pipeline.

Provides functions for type checking, duplicate detection, and missing
value analysis to ensure data quality before modelling.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.preprocessing.config import EXPECTED_DTYPES, FINAL_COLUMNS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_data_types(
    df: pd.DataFrame,
    expected_dtypes: Optional[Dict[str, str]] = None,
    coerce: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and optionally coerce column data types.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    expected_dtypes : dict, optional
        Mapping of column name → expected pandas dtype string.
        Defaults to :data:`config.EXPECTED_DTYPES`.
    coerce : bool, optional
        If *True* (default), attempt to convert mismatched columns to
        expected types. Conversion failures are logged and the column
        is left as-is.

    Returns
    -------
    tuple of (pd.DataFrame, dict)
        - The (possibly coerced) DataFrame.
        - A report dict with keys ``valid``, ``coerced``, ``failed``.
    """
    if expected_dtypes is None:
        expected_dtypes = EXPECTED_DTYPES

    report: Dict[str, List[str]] = {
        "valid": [],
        "coerced": [],
        "failed": [],
        "missing_columns": [],
    }

    for col, expected in expected_dtypes.items():
        if col not in df.columns:
            report["missing_columns"].append(col)
            logger.warning("Expected column '%s' not found in DataFrame.", col)
            continue

        actual = str(df[col].dtype)
        if actual == expected:
            report["valid"].append(col)
        elif coerce:
            df, success = _coerce_column(df, col, expected)
            if success:
                report["coerced"].append(col)
            else:
                report["failed"].append(col)
        else:
            report["failed"].append(col)
            logger.warning(
                "Column '%s' has dtype '%s', expected '%s'.",
                col,
                actual,
                expected,
            )

    logger.info("Data type validation report: %s", report)
    return df, report


def detect_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Detect and separate duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to check.
    subset : list of str, optional
        Columns to consider for duplication. Defaults to all columns.
    keep : str, optional
        Which occurrence to keep: 'first', 'last', or False (drop all).

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        - DataFrame with duplicates removed.
        - DataFrame containing only the duplicate rows (for inspection).
    """
    if subset is None:
        # Use available final columns as the subset
        subset = [c for c in FINAL_COLUMNS if c in df.columns]
        if not subset:
            subset = None  # Fall back to all columns

    duplicate_mask = df.duplicated(subset=subset, keep=keep)
    n_duplicates = duplicate_mask.sum()

    if n_duplicates > 0:
        logger.warning(
            "Detected %d duplicate rows (subset=%s).", n_duplicates, subset
        )
    else:
        logger.info("No duplicate rows detected.")

    duplicates_df = df[duplicate_mask].copy()
    df_clean = df[~duplicate_mask].reset_index(drop=True)

    return df_clean, duplicates_df


def detect_missing_values(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Analyse missing values across the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to inspect.

    Returns
    -------
    dict
        Report containing:
        - ``total_missing``: total NaN count.
        - ``total_cells``: total cell count.
        - ``missing_percentage``: overall percentage.
        - ``by_column``: dict of column → {count, percentage}.
        - ``rows_with_missing``: number of rows with at least one NaN.
    """
    total_cells = df.size
    total_missing = int(df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells else 0.0

    by_column: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        col_missing = int(df[col].isna().sum())
        col_pct = round((col_missing / len(df)) * 100, 2) if len(df) else 0.0
        by_column[col] = {"count": col_missing, "percentage": col_pct}

    rows_with_missing = int(df.isna().any(axis=1).sum())

    report = {
        "total_missing": total_missing,
        "total_cells": total_cells,
        "missing_percentage": missing_pct,
        "by_column": by_column,
        "rows_with_missing": rows_with_missing,
    }

    logger.info(
        "Missing value analysis: %d/%d cells (%.2f%%), %d rows affected.",
        total_missing,
        total_cells,
        missing_pct,
        rows_with_missing,
    )
    return report


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _coerce_column(
    df: pd.DataFrame, col: str, target_dtype: str
) -> Tuple[pd.DataFrame, bool]:
    """Attempt to coerce a column to the target dtype.

    Returns the DataFrame and a boolean indicating success.
    """
    try:
        if target_dtype in ("int64", "Int64"):
            # Convert through float first to handle NaN gracefully
            df[col] = pd.to_numeric(df[col], errors="coerce")
            # Use nullable integer if NaN values present
            if df[col].isna().any():
                df[col] = df[col].astype("Int64")
            else:
                df[col] = df[col].astype("int64")
        elif target_dtype == "float64":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        elif target_dtype == "object":
            df[col] = df[col].astype(str)
        else:
            df[col] = df[col].astype(target_dtype)

        logger.debug("Successfully coerced '%s' to %s.", col, target_dtype)
        return df, True

    except (ValueError, TypeError) as exc:
        logger.error("Failed to coerce '%s' to %s: %s", col, target_dtype, exc)
        return df, False
