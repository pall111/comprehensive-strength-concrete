"""
Formatting and display helpers for the inverse design CLI.

Provides terminal output formatting, table display, and banner utilities.
"""

import logging
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ANSI color codes
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RED = "\033[91m"
RESET = "\033[0m"
UNDERLINE = "\033[4m"


def print_banner() -> None:
    """Display the application banner."""
    banner = f"""
{BOLD}{'=' * 56}
{'=' * 56}

    AI Concrete Mix Recommendation System

{'=' * 56}
{'=' * 56}{RESET}
"""
    print(banner)


def print_section(title: str) -> None:
    """Print a section header."""
    print(f"\n{BOLD}{CYAN}{'─' * 56}")
    print(f"  {title}")
    print(f"{'─' * 56}{RESET}\n")


def print_success(message: str) -> None:
    """Print a success message."""
    print(f"  {GREEN}✓{RESET} {message}")


def print_warning(message: str) -> None:
    """Print a warning message."""
    print(f"  {YELLOW}⚠{RESET} {message}")


def print_error(message: str) -> None:
    """Print an error message."""
    print(f"  {RED}✗{RESET} {message}")


def print_info(message: str) -> None:
    """Print an info message."""
    print(f"  {CYAN}ℹ{RESET} {message}")


def format_recommendations_table(
    recommendations: pd.DataFrame,
) -> str:
    """Format recommendations as a displayable table.

    Parameters
    ----------
    recommendations : pd.DataFrame
        Ranked recommendations.

    Returns
    -------
    str
        Formatted table string.
    """
    display_cols = [
        "Rank",
        "Replacement_Percentage",
        "Water_Cement_Ratio",
        "Predicted_Strength",
        "Prediction_Error",
        "Score",
        "Confidence",
    ]
    available = [c for c in display_cols if c in recommendations.columns]
    df = recommendations[available].copy()

    # Format numeric columns
    if "Replacement_Percentage" in df.columns:
        df["Replacement_Percentage"] = df["Replacement_Percentage"].map(
            lambda x: f"{x:.1f}%"
        )
    if "Water_Cement_Ratio" in df.columns:
        df["Water_Cement_Ratio"] = df["Water_Cement_Ratio"].map(
            lambda x: f"{x:.3f}"
        )
    if "Predicted_Strength" in df.columns:
        df["Predicted_Strength"] = df["Predicted_Strength"].map(
            lambda x: f"{x:.2f} MPa"
        )
    if "Prediction_Error" in df.columns:
        df["Prediction_Error"] = df["Prediction_Error"].map(
            lambda x: f"±{x:.3f} MPa"
        )
    if "Score" in df.columns:
        df["Score"] = df["Score"].map(lambda x: f"{x:.4f}")
    if "Confidence" in df.columns:
        df["Confidence"] = df["Confidence"].map(lambda x: f"{x:.1f}%")

    # Rename for display
    rename_map = {
        "Replacement_Percentage": "Fly Ash %",
        "Water_Cement_Ratio": "W/C Ratio",
        "Predicted_Strength": "Predicted Strength",
        "Prediction_Error": "Error",
    }
    df = df.rename(columns=rename_map)

    return df.to_string(index=False)


def format_contribution_table(contribution_table: pd.DataFrame) -> str:
    """Format the SHAP contribution table for terminal display.

    Parameters
    ----------
    contribution_table : pd.DataFrame
        From explainer module.

    Returns
    -------
    str
        Formatted string.
    """
    lines = []
    lines.append(f"{'Feature':<25} {'Contribution':>15}")
    lines.append("─" * 42)

    for _, row in contribution_table.iterrows():
        feature = row["Feature"]
        contrib = row["Contribution"]
        direction = row["Direction"]

        color = GREEN if direction == "Positive" else RED
        lines.append(f"  {feature:<23} {color}{contrib:>13}{RESET}")

    return "\n".join(lines)


def highlight_best(text: str) -> str:
    """Wrap text with highlight formatting."""
    return f"{BOLD}{GREEN}{text}{RESET}"
