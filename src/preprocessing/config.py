"""
Configuration constants for the preprocessing pipeline.

Centralizes column names, expected data types, and default parameters
so that changes propagate consistently across all modules.
"""

from typing import Dict, List

# ---------------------------------------------------------------------------
# Final tidy-format column specification
# ---------------------------------------------------------------------------
FINAL_COLUMNS: List[str] = [
    "Mix",
    "Replacement_Percentage",
    "Water_Cement_Ratio",
    "Age",
    "Strength",
]

# Expected data types for validation
EXPECTED_DTYPES: Dict[str, str] = {
    "Mix": "object",
    "Replacement_Percentage": "float64",
    "Water_Cement_Ratio": "float64",
    "Age": "int64",
    "Strength": "float64",
}

# ---------------------------------------------------------------------------
# Common header aliases (raw → standard) to handle naming inconsistencies
# ---------------------------------------------------------------------------
COLUMN_ALIASES: Dict[str, str] = {
    # Mix identifiers
    "mix": "Mix",
    "mix_id": "Mix",
    "mix id": "Mix",
    "mix design": "Mix",
    "sample": "Mix",
    # Fly ash replacement aliases
    "replacement_percentage": "Replacement_Percentage",
    "replacement percentage": "Replacement_Percentage",
    "replacement (%)": "Replacement_Percentage",
    "replacement%": "Replacement_Percentage",
    "fly ash (%)": "Replacement_Percentage",
    "fly_ash_percentage": "Replacement_Percentage",
    "fa (%)": "Replacement_Percentage",
    "% replacement": "Replacement_Percentage",
    "wfs (%)": "Replacement_Percentage",
    "foundry sand (%)": "Replacement_Percentage",
    "waste foundry sand (%)": "Replacement_Percentage",
    "fs (%)": "Replacement_Percentage",
    # Water-cement ratio
    "water_cement_ratio": "Water_Cement_Ratio",
    "water cement ratio": "Water_Cement_Ratio",
    "w/c": "Water_Cement_Ratio",
    "w/c ratio": "Water_Cement_Ratio",
    "w_c_ratio": "Water_Cement_Ratio",
    "water/cement": "Water_Cement_Ratio",
    # Age
    "age": "Age",
    "age (days)": "Age",
    "curing age": "Age",
    "curing_age": "Age",
    "days": "Age",
    # Strength
    "strength": "Strength",
    "compressive strength": "Strength",
    "compressive_strength": "Strength",
    "compressive strength (mpa)": "Strength",
    "strength (mpa)": "Strength",
    "cs (mpa)": "Strength",
    "fc (mpa)": "Strength",
}

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------
DEFAULT_SHEET_NAME: int = 0  # First sheet
MAX_HEADER_ROWS: int = 3  # Max rows to scan for merged headers
OUTPUT_CSV_NAME: str = "cleaned_concrete_data.csv"
