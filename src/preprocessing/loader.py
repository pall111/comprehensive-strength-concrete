"""
Data loading utilities for Excel-based concrete mix datasets.

Handles common real-world issues such as merged/multi-row headers,
inconsistent sheet layouts, and encoding problems.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd

from src.preprocessing.config import (
    COLUMN_ALIASES,
    DEFAULT_SHEET_NAME,
    MAX_HEADER_ROWS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_excel_dataset(
    filepath: Union[str, Path],
    sheet_name: Union[str, int] = DEFAULT_SHEET_NAME,
    header_rows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Load an Excel dataset and return a clean single-row-header DataFrame.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file (.xlsx or .xls).
    sheet_name : str or int, optional
        Sheet name or zero-based index (default: first sheet).
    header_rows : list of int, optional
        Explicit row indices to use as header. If *None*, the function
        will auto-detect merged or multi-row headers.

    Returns
    -------
    pd.DataFrame
        DataFrame with a single flattened header row.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file cannot be parsed or results in an empty DataFrame.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    logger.info("Loading dataset from %s (sheet=%s)", filepath, sheet_name)

    try:
        # First, try loading without header to inspect structure
        raw = pd.read_excel(
            filepath, sheet_name=sheet_name, header=None, nrows=5
        )
        # Detect if the dataset has merged/multi-row headers
        structured_df = _try_structured_load(filepath, sheet_name, raw)
        if structured_df is not None:
            df = structured_df
        elif header_rows is not None:
            df = pd.read_excel(
                filepath, sheet_name=sheet_name, header=header_rows
            )
        else:
            header_rows_detected = detect_merged_headers(filepath, sheet_name)
            df = pd.read_excel(
                filepath, sheet_name=sheet_name, header=header_rows_detected
            )
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        logger.error("Failed to read Excel file: %s", exc)
        raise ValueError(f"Unable to parse Excel file: {exc}") from exc

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = _flatten_multiindex_columns(df.columns)
        logger.info("Flattened multi-level column headers.")

    # Standardize column names
    df = _standardize_column_names(df)

    if df.empty:
        raise ValueError("Loaded DataFrame is empty after header processing.")

    logger.info(
        "Dataset loaded successfully: %d rows × %d columns",
        len(df),
        len(df.columns),
    )
    return df


def detect_merged_headers(
    filepath: Union[str, Path],
    sheet_name: Union[str, int] = DEFAULT_SHEET_NAME,
    max_rows: int = MAX_HEADER_ROWS,
) -> Union[int, List[int]]:
    """Detect whether the Excel file uses merged or multi-row headers.

    Heuristic: reads the first *max_rows* rows without a header assignment
    and checks for patterns indicative of merged cells (NaN-heavy rows
    followed by label rows).

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file.
    sheet_name : str or int, optional
        Sheet to inspect.
    max_rows : int, optional
        Maximum number of top rows to inspect (default from config).

    Returns
    -------
    int or list of int
        Row index (or indices) to use as the header parameter for
        ``pd.read_excel``.
    """
    filepath = Path(filepath)
    logger.debug("Detecting headers in first %d rows of %s", max_rows, filepath)

    try:
        raw = pd.read_excel(
            filepath,
            sheet_name=sheet_name,
            header=None,
            nrows=max_rows,
        )
    except Exception as exc:
        logger.warning("Header detection failed, defaulting to row 0: %s", exc)
        return 0

    header_candidates: List[int] = []

    for idx in range(len(raw)):
        row = raw.iloc[idx]
        non_null_ratio = row.notna().sum() / len(row)
        # A header row typically has mostly non-null string values
        string_ratio = sum(
            isinstance(v, str) for v in row.values
        ) / max(len(row), 1)

        if non_null_ratio > 0.5 and string_ratio > 0.5:
            header_candidates.append(idx)

    if not header_candidates:
        logger.debug("No multi-row header detected; using row 0.")
        return 0

    if len(header_candidates) == 1:
        logger.debug("Single header row detected: row %d", header_candidates[0])
        return header_candidates[0]

    # Multiple header rows detected (merged header pattern)
    logger.info("Multi-row header detected: rows %s", header_candidates)
    return header_candidates


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _try_structured_load(
    filepath: Path,
    sheet_name: Union[str, int],
    raw_preview: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """Attempt to load a dataset with known merged-header patterns.

    Specifically handles the concrete compressive-strength dataset pattern
    where row 0 is a merged title, row 1 has column labels, row 2 has
    sub-headers (ages), and data starts at row 3.

    Returns None if the pattern is not recognized.
    """
    import re

    # Check for the concrete dataset pattern:
    # Row 0 contains a merged title like "Compressive Strength"
    # Row 1 has actual column labels
    first_cell = str(raw_preview.iloc[0, 0]).strip().lower() if pd.notna(raw_preview.iloc[0, 0]) else ""

    if "strength" not in first_cell and "compressive" not in first_cell:
        return None

    logger.info("Detected merged-header concrete dataset pattern.")

    # Load all data without header
    raw = pd.read_excel(filepath, sheet_name=sheet_name, header=None)

    # Row 1 contains column labels, row 2 contains age sub-headers
    # Data starts at row 3
    header_row = raw.iloc[1]
    age_sub_row = raw.iloc[2]
    data = raw.iloc[3:].reset_index(drop=True)

    # Identify columns by position using row 1 labels
    col_map = {}
    for idx, val in enumerate(header_row):
        if pd.notna(val):
            col_map[idx] = str(val).strip()

    # Identify strength columns (contain "Compressive Strength" and days)
    strength_cols = {}  # age -> column index
    for idx, label in col_map.items():
        if "compressive strength" in label.lower():
            # Extract age from label
            age_match = re.search(r"(\d+)\s*days?", label.lower())
            if age_match:
                strength_cols[int(age_match.group(1))] = idx

    # Also check age sub-row for Load columns
    load_cols = {}  # age -> column index
    if "load" in col_map.get(1, "").lower():
        for idx in range(1, len(age_sub_row)):
            val = age_sub_row.iloc[idx]
            if pd.notna(val):
                try:
                    age_val = int(float(val))
                    load_cols[age_val] = idx
                except (ValueError, TypeError):
                    pass

    if not strength_cols:
        logger.debug("No strength columns identified in structured load.")
        return None

    # Build the tidy dataframe directly
    # Identify Mix column (index 0) and W/c ratio column
    mix_col_idx = 0
    wc_col_idx = None
    for idx, label in col_map.items():
        if "w/c" in label.lower() or "water" in label.lower():
            wc_col_idx = idx
            break

    rows = []
    for _, row in data.iterrows():
        mix_val = row.iloc[mix_col_idx] if pd.notna(row.iloc[mix_col_idx]) else None
        wc_val = row.iloc[wc_col_idx] if wc_col_idx is not None and pd.notna(row.iloc[wc_col_idx]) else None

        for age, col_idx in strength_cols.items():
            strength_val = row.iloc[col_idx]
            if pd.notna(strength_val):
                rows.append({
                    "Mix": mix_val,
                    "Water_Cement_Ratio": wc_val,
                    "Age": age,
                    "Strength": strength_val,
                })

    if not rows:
        return None

    df = pd.DataFrame(rows)

    # Extract replacement percentage from Mix name
    df["Replacement_Percentage"] = df["Mix"].apply(_extract_replacement_pct)

    # Reorder columns
    final_order = ["Mix", "Replacement_Percentage", "Water_Cement_Ratio", "Age", "Strength"]
    df = df[[c for c in final_order if c in df.columns]]

    logger.info(
        "Structured load produced %d rows × %d columns.",
        len(df), len(df.columns),
    )
    return df


def _extract_replacement_pct(mix_name) -> Optional[float]:
    """Extract WFS (Waste Foundry Sand) replacement percentage from a mix designation.

    Patterns handled:
    - 'CM' → 0.0 (control mix, 0% WFS)
    - 'FS100' → 0.0 (100% foundry sand only — special reference mix)
    - 'O100S90FS10' → 10.0 (10% natural sand replaced by WFS)
    - 'O100S85FS17.5' → 17.5
    """
    import re

    if pd.isna(mix_name):
        return None

    name = str(mix_name).strip().upper()

    # Control mix
    if name in ("CM", "FS100"):
        return 0.0

    # Pattern: ...FS<number>
    match = re.search(r"FS(\d+\.?\d*)", name)
    if match:
        return float(match.group(1))

    return None


def _flatten_multiindex_columns(columns: pd.MultiIndex) -> List[str]:
    """Flatten a pandas MultiIndex into single-string column names.

    Joins non-empty level values with an underscore and strips whitespace.
    """
    flat: List[str] = []
    for col_tuple in columns:
        parts = [
            str(part).strip()
            for part in col_tuple
            if pd.notna(part) and str(part).strip() != ""
        ]
        flat.append("_".join(parts) if parts else "Unnamed")
    return flat


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw column names to standard names using the alias dictionary.

    Matching is case-insensitive. Columns without a known alias are
    kept with basic whitespace/newline cleanup.
    """
    rename_map = {}
    for col in df.columns:
        col_lower = str(col).strip().lower().replace("\n", " ")
        if col_lower in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[col_lower]
        else:
            # Basic cleanup: strip whitespace
            cleaned = str(col).strip().replace("\n", " ")
            if cleaned != col:
                rename_map[col] = cleaned

    if rename_map:
        df = df.rename(columns=rename_map)
        logger.debug("Renamed columns: %s", rename_map)

    return df
