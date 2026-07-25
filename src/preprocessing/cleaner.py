"""
Data cleaning and tidy-format conversion for concrete mix datasets.

Transforms raw loaded DataFrames into the canonical tidy format with
columns: Mix, Replacement_Percentage, Water_Cement_Ratio, Age, Strength.
"""

import logging
from typing import List, Optional

import pandas as pd

from src.preprocessing.config import FINAL_COLUMNS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply standard cleaning operations to the raw DataFrame.

    Operations performed:
    1. Drop fully empty rows and columns.
    2. Strip whitespace from string columns.
    3. Remove rows where all target columns are NaN.
    4. Reset index.

    Parameters
    ----------
    df : pd.DataFrame
        Raw (or partially processed) DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    initial_shape = df.shape
    logger.info("Starting dataset cleaning. Initial shape: %s", initial_shape)

    # 1. Drop fully empty rows/columns
    df = df.dropna(how="all", axis=0)
    df = df.dropna(how="all", axis=1)

    # 2. Strip whitespace from object (string) columns
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    # 3. Remove rows where all final target columns (if present) are NaN
    present_targets = [c for c in FINAL_COLUMNS if c in df.columns]
    if present_targets:
        df = df.dropna(subset=present_targets, how="all")

    # 4. Reset index
    df = df.reset_index(drop=True)

    logger.info(
        "Cleaning complete. Shape changed from %s to %s",
        initial_shape,
        df.shape,
    )
    return df


def convert_to_tidy_format(
    df: pd.DataFrame,
    id_vars: Optional[List[str]] = None,
    age_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Convert a wide-format DataFrame into tidy (long) format.

    Many concrete datasets store strength values across multiple age
    columns (e.g., "7 days", "28 days", "90 days"). This function melts
    those into rows with explicit Age and Strength columns.

    If the DataFrame already contains both 'Age' and 'Strength' columns,
    it is assumed to be in tidy format and returned with column selection
    only.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame (wide or long format).
    id_vars : list of str, optional
        Columns to keep as identifiers during melting. If *None*, auto-
        detected from FINAL_COLUMNS minus Age/Strength.
    age_columns : list of str, optional
        Column names representing different curing ages. If *None*, the
        function attempts to detect them by looking for numeric patterns
        (e.g., "7", "28", "90") or keywords like "days".

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame with columns matching FINAL_COLUMNS.

    Raises
    ------
    ValueError
        If required columns cannot be identified after transformation.
    """
    logger.info("Converting dataset to tidy format.")

    # Check if already in tidy format
    if "Age" in df.columns and "Strength" in df.columns:
        logger.info("Dataset appears to already be in tidy format.")
        return _select_final_columns(df)

    # Determine id_vars (columns to keep)
    if id_vars is None:
        id_vars = [
            c for c in df.columns
            if c in {"Mix", "Replacement_Percentage", "Water_Cement_Ratio"}
        ]

    # Determine age/strength columns to melt
    if age_columns is None:
        age_columns = _detect_age_columns(df, exclude=id_vars)

    if not age_columns:
        logger.warning(
            "No age columns detected for melting. "
            "Returning DataFrame as-is with final column selection."
        )
        return _select_final_columns(df)

    logger.info("Melting age columns: %s", age_columns)

    # Melt wide → long
    df_long = df.melt(
        id_vars=id_vars,
        value_vars=age_columns,
        var_name="Age",
        value_name="Strength",
    )

    # Parse age values to integer days
    df_long["Age"] = df_long["Age"].apply(_parse_age_value)

    # Drop rows where Strength is missing after melt
    df_long = df_long.dropna(subset=["Strength"])
    df_long = df_long.reset_index(drop=True)

    logger.info("Tidy format produced: %d rows × %d columns", *df_long.shape)
    return _select_final_columns(df_long)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _detect_age_columns(
    df: pd.DataFrame, exclude: List[str]
) -> List[str]:
    """Heuristically detect columns representing curing ages.

    Looks for column names that are numeric or contain age-related
    keywords (e.g., 'days', 'd', age numbers like 7, 14, 28).
    """
    candidates: List[str] = []
    age_keywords = {"day", "days", "d"}

    for col in df.columns:
        if col in exclude:
            continue
        col_lower = str(col).strip().lower()

        # Check if column name is purely numeric (e.g., "7", "28", "90")
        try:
            int(col_lower.replace(" ", ""))
            candidates.append(col)
            continue
        except ValueError:
            pass

        # Check for age-related keywords
        if any(kw in col_lower for kw in age_keywords):
            candidates.append(col)
            continue

        # Check pattern like "7d", "28 days", "90-day"
        import re
        if re.match(r"^\d+\s*[-_]?\s*(d|day|days)$", col_lower):
            candidates.append(col)

    return candidates


def _parse_age_value(value) -> Optional[int]:
    """Extract integer age (days) from a column name or cell value.

    Handles formats: "7", "28 days", "7d", "90-day", etc.
    """
    import re

    if pd.isna(value):
        return None

    s = str(value).strip().lower()

    # Extract leading digits
    match = re.match(r"(\d+)", s)
    if match:
        return int(match.group(1))

    return None


def _select_final_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select and order columns to match FINAL_COLUMNS specification.

    Missing columns are retained as-is to allow downstream error
    reporting rather than silently dropping data.
    """
    available = [c for c in FINAL_COLUMNS if c in df.columns]
    missing = [c for c in FINAL_COLUMNS if c not in df.columns]

    if missing:
        logger.warning(
            "The following expected columns are missing: %s", missing
        )

    # Keep available final columns plus any extras for transparency
    extra_cols = [c for c in df.columns if c not in FINAL_COLUMNS]
    if extra_cols:
        logger.debug("Extra columns retained: %s", extra_cols)

    return df[available + extra_cols]
