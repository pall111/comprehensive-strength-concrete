"""
Orchestration pipeline for the complete preprocessing workflow.

Ties together loading, cleaning, validation, and export into a single
callable that can be invoked from scripts or notebooks.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.preprocessing.cleaner import clean_dataset, convert_to_tidy_format
from src.preprocessing.config import FINAL_COLUMNS, OUTPUT_CSV_NAME
from src.preprocessing.loader import load_excel_dataset
from src.preprocessing.summary import generate_preprocessing_summary
from src.preprocessing.validator import (
    detect_duplicates,
    detect_missing_values,
    validate_data_types,
)

logger = logging.getLogger(__name__)


def run_preprocessing_pipeline(
    filepath: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    sheet_name: Union[str, int] = 0,
    header_rows: Optional[List[int]] = None,
    save_csv: bool = True,
) -> Dict[str, Any]:
    """Execute the full preprocessing pipeline end-to-end.

    Workflow:
    1. Load Excel dataset (handling merged headers).
    2. Clean the raw data.
    3. Convert to tidy (long) format.
    4. Validate data types (with coercion).
    5. Detect and remove duplicates.
    6. Detect missing values.
    7. Generate summary report.
    8. Optionally save cleaned CSV.

    Parameters
    ----------
    filepath : str or Path
        Path to the source Excel file.
    output_dir : str or Path, optional
        Directory where cleaned CSV is saved. Defaults to parent of
        *filepath*.
    sheet_name : str or int, optional
        Sheet to load (default: first sheet).
    header_rows : list of int, optional
        Explicit header row indices (auto-detected if *None*).
    save_csv : bool, optional
        Whether to save the cleaned dataset as CSV (default: True).

    Returns
    -------
    dict
        Keys:
        - ``dataframe``: final cleaned pd.DataFrame
        - ``summary``: preprocessing summary dict
        - ``output_path``: path to saved CSV (or *None*)
        - ``duplicates``: DataFrame of removed duplicates
        - ``missing_report``: missing value analysis
        - ``validation_report``: data type validation results
    """
    filepath = Path(filepath)
    if output_dir is None:
        output_dir = filepath.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("STARTING PREPROCESSING PIPELINE")
    logger.info("Input:  %s", filepath)
    logger.info("Output: %s", output_dir)
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Load
    # ------------------------------------------------------------------
    logger.info("[1/7] Loading dataset...")
    df_raw = load_excel_dataset(
        filepath, sheet_name=sheet_name, header_rows=header_rows
    )
    df_raw_copy = df_raw.copy()  # Keep original for summary comparison

    # ------------------------------------------------------------------
    # Step 2: Clean
    # ------------------------------------------------------------------
    logger.info("[2/7] Cleaning dataset...")
    df = clean_dataset(df_raw)

    # ------------------------------------------------------------------
    # Step 3: Convert to tidy format
    # ------------------------------------------------------------------
    logger.info("[3/7] Converting to tidy format...")
    df = convert_to_tidy_format(df)

    # ------------------------------------------------------------------
    # Step 4: Validate data types
    # ------------------------------------------------------------------
    logger.info("[4/7] Validating data types...")
    df, validation_report = validate_data_types(df, coerce=True)

    # ------------------------------------------------------------------
    # Step 5: Detect and remove duplicates
    # ------------------------------------------------------------------
    logger.info("[5/7] Detecting duplicates...")
    df, duplicates_df = detect_duplicates(df)
    n_duplicates = len(duplicates_df)

    # ------------------------------------------------------------------
    # Step 6: Detect missing values
    # ------------------------------------------------------------------
    logger.info("[6/7] Analysing missing values...")
    missing_report = detect_missing_values(df)

    # ------------------------------------------------------------------
    # Step 7: Save and summarize
    # ------------------------------------------------------------------
    output_path: Optional[str] = None
    if save_csv:
        output_path = str(output_dir / OUTPUT_CSV_NAME)
        save_cleaned_csv(df, output_path)

    logger.info("[7/7] Generating preprocessing summary...")
    summary = generate_preprocessing_summary(
        df_raw=df_raw_copy,
        df_clean=df,
        validation_report=validation_report,
        missing_report=missing_report,
        duplicates_removed=n_duplicates,
        output_path=output_path,
    )

    logger.info("PREPROCESSING PIPELINE COMPLETE")

    return {
        "dataframe": df,
        "summary": summary,
        "output_path": output_path,
        "duplicates": duplicates_df,
        "missing_report": missing_report,
        "validation_report": validation_report,
    }


def save_cleaned_csv(df: pd.DataFrame, output_path: Union[str, Path]) -> None:
    """Save the cleaned DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame to persist.
    output_path : str or Path
        Destination file path.

    Raises
    ------
    IOError
        If writing fails.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info("Cleaned dataset saved to: %s", output_path)
    except OSError as exc:
        logger.error("Failed to save CSV: %s", exc)
        raise IOError(f"Could not write to {output_path}: {exc}") from exc
