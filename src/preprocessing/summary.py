"""
Preprocessing summary generation.

Produces a comprehensive report of the preprocessing pipeline results,
useful for logging, documentation, and reproducibility.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def generate_preprocessing_summary(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    validation_report: Optional[Dict[str, Any]] = None,
    missing_report: Optional[Dict[str, Any]] = None,
    duplicates_removed: int = 0,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive preprocessing summary.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Original raw DataFrame (before cleaning).
    df_clean : pd.DataFrame
        Final cleaned DataFrame.
    validation_report : dict, optional
        Output from :func:`validate_data_types`.
    missing_report : dict, optional
        Output from :func:`detect_missing_values`.
    duplicates_removed : int, optional
        Number of duplicate rows removed.
    output_path : str, optional
        Path where the cleaned CSV was saved.

    Returns
    -------
    dict
        Summary dictionary with all preprocessing metadata.
    """
    summary: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "raw_shape": {"rows": len(df_raw), "columns": len(df_raw.columns)},
        "clean_shape": {"rows": len(df_clean), "columns": len(df_clean.columns)},
        "rows_removed": len(df_raw) - len(df_clean),
        "columns_removed": len(df_raw.columns) - len(df_clean.columns),
        "duplicates_removed": duplicates_removed,
        "final_columns": list(df_clean.columns),
        "final_dtypes": {
            col: str(dtype) for col, dtype in df_clean.dtypes.items()
        },
        "output_path": output_path,
    }

    # Descriptive statistics of the final dataset
    if not df_clean.empty:
        numeric_cols = df_clean.select_dtypes(include=["number"]).columns
        summary["numeric_stats"] = {}
        for col in numeric_cols:
            col_data = df_clean[col].dropna()
            if col_data.empty:
                summary["numeric_stats"][col] = {
                    "min": None,
                    "max": None,
                    "mean": None,
                    "std": None,
                    "median": None,
                }
            else:
                summary["numeric_stats"][col] = {
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "mean": round(float(col_data.mean()), 4),
                    "std": round(float(col_data.std()), 4),
                    "median": float(col_data.median()),
                }

    if validation_report is not None:
        summary["validation"] = validation_report

    if missing_report is not None:
        summary["missing_values"] = missing_report

    # Log the summary
    _log_summary(summary)

    return summary


def _log_summary(summary: Dict[str, Any]) -> None:
    """Pretty-print key summary metrics to the logger."""
    logger.info("=" * 60)
    logger.info("PREPROCESSING SUMMARY")
    logger.info("=" * 60)
    logger.info("Timestamp:          %s", summary["timestamp"])
    logger.info(
        "Raw shape:          %d rows × %d columns",
        summary["raw_shape"]["rows"],
        summary["raw_shape"]["columns"],
    )
    logger.info(
        "Clean shape:        %d rows × %d columns",
        summary["clean_shape"]["rows"],
        summary["clean_shape"]["columns"],
    )
    logger.info("Rows removed:       %d", summary["rows_removed"])
    logger.info("Duplicates removed: %d", summary["duplicates_removed"])
    logger.info("Final columns:      %s", summary["final_columns"])

    if summary.get("output_path"):
        logger.info("Output saved to:    %s", summary["output_path"])
    logger.info("=" * 60)
