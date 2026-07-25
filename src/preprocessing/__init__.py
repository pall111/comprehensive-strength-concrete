"""
Preprocessing package for concrete mix design datasets.

Provides reusable utilities for loading, cleaning, validating,
and transforming raw Excel datasets into analysis-ready tidy format.
"""

from src.preprocessing.loader import load_excel_dataset, detect_merged_headers
from src.preprocessing.cleaner import clean_dataset, convert_to_tidy_format
from src.preprocessing.validator import (
    validate_data_types,
    detect_duplicates,
    detect_missing_values,
)
from src.preprocessing.summary import generate_preprocessing_summary
from src.preprocessing.pipeline import run_preprocessing_pipeline

__all__ = [
    "load_excel_dataset",
    "detect_merged_headers",
    "clean_dataset",
    "convert_to_tidy_format",
    "validate_data_types",
    "detect_duplicates",
    "detect_missing_values",
    "generate_preprocessing_summary",
    "run_preprocessing_pipeline",
]
