"""
Script to run the preprocessing pipeline on the concrete mix dataset.

Usage:
    python run_pipeline.py
"""

import logging
import sys

# Configure logging to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)

from src.preprocessing import run_preprocessing_pipeline  # noqa: E402


def main() -> None:
    """Run the preprocessing pipeline."""
    results = run_preprocessing_pipeline(
        filepath="data/raw/work_statistical_sampling_356_joint.xlsx",
        output_dir="data/processed",
        save_csv=True,
    )

    df = results["dataframe"]
    print("\n" + "=" * 60)
    print("FINAL CLEANED DATAFRAME")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 10 rows:\n{df.head(10).to_string()}")
    print(f"\nData types:\n{df.dtypes}")


if __name__ == "__main__":
    main()
