"""
AI Concrete Mix Recommendation System - Entry Point.

Usage:
    python inverse_design.py

Interactively recommends optimal concrete mixes based on user-defined
engineering requirements using a trained ML model with SHAP explanations.
"""

import logging
import sys
from pathlib import Path

# Ensure output directory exists BEFORE setting up file logging
Path("outputs/recommendations/shap").mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler("outputs/recommendations/run.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)

# Suppress verbose library logs
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("shap").setLevel(logging.WARNING)
logging.getLogger("sklearn").setLevel(logging.WARNING)

from src.inverse_design import run_cli  # noqa: E402


if __name__ == "__main__":
    try:
        run_cli()
    except KeyboardInterrupt:
        print("\n\n  Operation cancelled by user.")
        sys.exit(0)
    except Exception as exc:
        logging.error("Unexpected error: %s", exc, exc_info=True)
        print(f"\n  Error: {exc}")
        sys.exit(1)
