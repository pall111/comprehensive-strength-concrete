"""
Interactive terminal interface for the AI Concrete Mix Recommendation System.

Collects user inputs, runs the recommendation engine, and displays
results with SHAP explanations and report export.
"""

import logging
import sys
from typing import Optional, Tuple

from src.inverse_design.constraints import (
    ALLOWED_AGES,
    REPLACEMENT_MAX,
    WC_RATIO_MAX,
    WC_RATIO_MIN,
    DesignConstraints,
)
from src.inverse_design.recommender import MixRecommender
from src.inverse_design.report_generator import generate_report
from src.inverse_design.utils import (
    BOLD,
    CYAN,
    GREEN,
    RED,
    RESET,
    YELLOW,
    format_contribution_table,
    format_recommendations_table,
    highlight_best,
    print_banner,
    print_error,
    print_info,
    print_section,
    print_success,
    print_warning,
)

logger = logging.getLogger(__name__)


def run_cli() -> None:
    """Run the interactive CLI application."""
    print_banner()

    # Collect user inputs
    constraints = _collect_inputs()

    print_section("Processing")
    print_info("Initializing recommendation engine...")

    try:
        recommender = MixRecommender()
    except FileNotFoundError as e:
        print_error(str(e))
        print_error(
            "Please run the ML pipeline first:\n"
            "    python run_pipeline.py\n"
            "    Then run the ML training."
        )
        sys.exit(1)

    print_success("Model loaded successfully.")
    print_info("Generating and evaluating candidate mixes...")

    # Run recommendation
    results = recommender.recommend(constraints, explain=True)

    # Display results
    _display_results(results)

    # Display SHAP explanation
    if results.get("explanation"):
        _display_explanation(results["explanation"])

    # Export reports
    _export_reports(results)

    print_section("Complete")
    print_success("Recommendation engine finished successfully.")


# ---------------------------------------------------------------------------
# Input collection
# ---------------------------------------------------------------------------


def _collect_inputs() -> DesignConstraints:
    """Interactively collect user inputs."""
    print_section("Input Parameters")

    # 1. Target strength
    target_strength = _input_float(
        "  1. Desired Compressive Strength (MPa): ",
        min_val=0.1,
    )

    # 2. Curing age
    print(f"\n     Allowed values: {ALLOWED_AGES}")
    curing_age = _input_int(
        "  2. Desired Curing Age (days): ",
        allowed=ALLOWED_AGES,
    )

    # 3. Max replacement %
    max_replacement = _input_float(
        f"\n  3. Maximum WFS (Waste Foundry Sand) Replacement % (0-{REPLACEMENT_MAX}): ",
        min_val=0.0,
    )

    # 4. Water-cement ratio
    print(f"\n  4. Water Cement Ratio:")
    print(f"     A) Enter exact value")
    print(f"     B) Search automatically ({WC_RATIO_MIN} to {WC_RATIO_MAX})")
    wc_choice = input(f"     Choose [A/B] (default: B): ").strip().upper()

    wc_ratio: Optional[float] = None
    wc_ratio_range: Optional[Tuple[float, float]] = None

    if wc_choice == "A":
        wc_ratio = _input_float(
            "     Enter exact W/C ratio: ",
            min_val=0.1,
            max_val=1.0,
        )
    else:
        wc_ratio_range = (WC_RATIO_MIN, WC_RATIO_MAX)
        print_info(
            f"Will search W/C ratio between {WC_RATIO_MIN} and {WC_RATIO_MAX}."
        )

    # 5. Max error
    max_error_input = input(
        "\n  5. Maximum acceptable prediction error (MPa) [default: 0.5]: "
    ).strip()
    max_error = float(max_error_input) if max_error_input else 0.5

    # 6. Number of recommendations
    top_k_input = input(
        "\n  6. Number of recommendations to display [default: 5]: "
    ).strip()
    top_k = int(top_k_input) if top_k_input else 5

    # Build constraints
    constraints = DesignConstraints(
        target_strength=target_strength,
        curing_age=curing_age,
        max_replacement_pct=max_replacement,
        wc_ratio=wc_ratio,
        wc_ratio_range=wc_ratio_range,
        max_error=max_error,
        top_k=top_k,
    )

    # Confirm
    print_section("Confirmed Parameters")
    print(f"  Target Strength:   {target_strength} MPa")
    print(f"  Curing Age:        {curing_age} days")
    print(f"  Max Replacement:   {max_replacement}%")
    if wc_ratio:
        print(f"  W/C Ratio:         {wc_ratio}")
    else:
        print(f"  W/C Ratio:         Auto-search ({WC_RATIO_MIN} - {WC_RATIO_MAX})")
    print(f"  Max Error:         ±{max_error} MPa")
    print(f"  Top K:             {top_k}")

    return constraints


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------


def _display_results(results: dict) -> None:
    """Display the recommendation results."""
    recommendations = results["recommendations"]
    candidates_count = results["candidates_count"]

    print_section("Recommendations")
    print_info(f"Evaluated {candidates_count} candidate mixes.")
    print()

    if recommendations.empty:
        print_warning("No recommendations found within constraints.")
        return

    # Display table
    table = format_recommendations_table(recommendations)
    print(table)

    # Highlight best
    best = recommendations.iloc[0]
    print(f"\n  {BOLD}{GREEN}★ BEST RECOMMENDATION:{RESET}")
    print(f"    WFS Replacement:     {best['Replacement_Percentage']:.1f}%")
    print(f"    W/C Ratio:           {best['Water_Cement_Ratio']:.3f}")
    print(f"    Predicted Strength:  {best['Predicted_Strength']:.2f} MPa")
    print(f"    Prediction Error:    ±{best['Prediction_Error']:.3f} MPa")
    print(f"    Overall Score:       {best['Score']:.4f}")
    print(f"    Confidence:          {best['Confidence']:.1f}%")


def _display_explanation(explanation: dict) -> None:
    """Display SHAP explanation in the terminal."""
    print_section("Explainable AI - SHAP Analysis")

    # Feature contribution table
    print(f"  {BOLD}Feature Contributions:{RESET}\n")
    table = format_contribution_table(explanation["contribution_table"])
    print(table)
    print(f"\n  Base value (expected): {explanation['base_value']:.2f} MPa")

    # Engineering interpretation
    print_section("Engineering Interpretation")
    eng_text = explanation["engineering_explanation"]
    # Print with indentation
    for paragraph in eng_text.split("\n\n"):
        wrapped = _wrap_text(paragraph, indent=4)
        print(wrapped)
        print()

    # Saved files
    print_success(f"Waterfall plot saved: {explanation['waterfall_path']}")
    print_success(f"Force plot saved:     {explanation['force_path']}")


def _export_reports(results: dict) -> None:
    """Export all report formats."""
    print_section("Exporting Reports")

    try:
        paths = generate_report(results)
        for fmt, path in paths.items():
            print_success(f"{fmt.upper():>5} → {path}")
    except Exception as exc:
        print_error(f"Report export failed: {exc}")
        logger.error("Report export error: %s", exc)


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _input_float(
    prompt: str,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    """Get a float input from the user with validation."""
    while True:
        try:
            val = float(input(prompt).strip())
            if min_val is not None and val < min_val:
                print_error(f"Value must be >= {min_val}")
                continue
            if max_val is not None and val > max_val:
                print_error(f"Value must be <= {max_val}")
                continue
            return val
        except ValueError:
            print_error("Please enter a valid number.")


def _input_int(
    prompt: str,
    allowed: Optional[list] = None,
) -> int:
    """Get an integer input from the user with validation."""
    while True:
        try:
            val = int(input(prompt).strip())
            if allowed and val not in allowed:
                print_error(f"Value must be one of {allowed}")
                continue
            return val
        except ValueError:
            print_error("Please enter a valid integer.")


def _wrap_text(text: str, indent: int = 0, width: int = 72) -> str:
    """Wrap text with indentation."""
    import textwrap
    prefix = " " * indent
    return textwrap.fill(
        text, width=width, initial_indent=prefix, subsequent_indent=prefix
    )
