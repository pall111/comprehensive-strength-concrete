"""
Report export: CSV, Excel, JSON, and PDF.

Generates and saves comprehensive reports containing input parameters,
recommended mixes, prediction scores, SHAP contributions, and
engineering explanation.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)

REPORTS_DIR: str = "outputs/recommendations"


def generate_report(
    results: Dict[str, Any],
    output_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Generate and save all report formats.

    Parameters
    ----------
    results : dict
        Output from :meth:`MixRecommender.recommend`.
    output_dir : str, optional
        Directory for report files.

    Returns
    -------
    dict
        Mapping of format name → file path.
    """
    if output_dir is None:
        output_dir = REPORTS_DIR

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    paths = {}
    paths["csv"] = _export_csv(results, output_path, timestamp)
    paths["excel"] = _export_excel(results, output_path, timestamp)
    paths["json"] = _export_json(results, output_path, timestamp)
    paths["pdf"] = _export_pdf(results, output_path, timestamp)

    logger.info("Reports saved to: %s", output_dir)
    return paths


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------


def _export_csv(
    results: Dict[str, Any], output_path: Path, timestamp: str
) -> str:
    """Export recommendations as CSV."""
    filepath = output_path / f"recommendations_{timestamp}.csv"

    recommendations = results["recommendations"]
    export_cols = [
        "Rank", "Replacement_Percentage", "Water_Cement_Ratio",
        "Predicted_Strength", "Prediction_Error", "Score", "Confidence",
    ]
    available = [c for c in export_cols if c in recommendations.columns]
    recommendations[available].to_csv(filepath, index=False, encoding="utf-8")

    logger.info("CSV report saved: %s", filepath)
    return str(filepath)


# ---------------------------------------------------------------------------
# Excel Export
# ---------------------------------------------------------------------------


def _export_excel(
    results: Dict[str, Any], output_path: Path, timestamp: str
) -> str:
    """Export full report as multi-sheet Excel."""
    filepath = output_path / f"recommendations_{timestamp}.xlsx"

    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        # Sheet 1: Input Parameters
        constraints = results["constraints"]
        params_data = {
            "Parameter": [
                "Target Strength (MPa)",
                "Curing Age (days)",
                "Max Replacement (%)",
                "W/C Ratio",
                "Max Error (MPa)",
                "Top K",
            ],
            "Value": [
                constraints.target_strength,
                constraints.curing_age,
                constraints.max_replacement_pct,
                constraints.wc_ratio if constraints.wc_ratio else "Auto-search",
                constraints.max_error,
                constraints.top_k,
            ],
        }
        pd.DataFrame(params_data).to_excel(
            writer, sheet_name="Input Parameters", index=False
        )

        # Sheet 2: Recommendations
        recommendations = results["recommendations"]
        export_cols = [
            "Rank", "Replacement_Percentage", "Water_Cement_Ratio",
            "Predicted_Strength", "Prediction_Error", "Score", "Confidence",
        ]
        available = [c for c in export_cols if c in recommendations.columns]
        recommendations[available].to_excel(
            writer, sheet_name="Recommendations", index=False
        )

        # Sheet 3: SHAP Contributions
        explanation = results.get("explanation")
        if explanation and "contribution_table" in explanation:
            explanation["contribution_table"].to_excel(
                writer, sheet_name="SHAP Contributions", index=False
            )

        # Sheet 4: Engineering Explanation
        if explanation and "engineering_explanation" in explanation:
            explanation_df = pd.DataFrame({
                "Engineering Explanation": [explanation["engineering_explanation"]]
            })
            explanation_df.to_excel(
                writer, sheet_name="Engineering Explanation", index=False
            )

    logger.info("Excel report saved: %s", filepath)
    return str(filepath)


# ---------------------------------------------------------------------------
# JSON Export
# ---------------------------------------------------------------------------


def _export_json(
    results: Dict[str, Any], output_path: Path, timestamp: str
) -> str:
    """Export report as JSON."""
    filepath = output_path / f"recommendations_{timestamp}.json"

    constraints = results["constraints"]
    recommendations = results["recommendations"]
    explanation = results.get("explanation")

    report = {
        "timestamp": datetime.now().isoformat(),
        "input_parameters": {
            "target_strength_mpa": constraints.target_strength,
            "curing_age_days": constraints.curing_age,
            "max_replacement_pct": constraints.max_replacement_pct,
            "wc_ratio": constraints.wc_ratio,
            "max_error_mpa": constraints.max_error,
            "top_k": constraints.top_k,
        },
        "candidates_evaluated": results["candidates_count"],
        "recommendations": [],
    }

    export_cols = [
        "Rank", "Replacement_Percentage", "Water_Cement_Ratio",
        "Predicted_Strength", "Prediction_Error", "Score", "Confidence",
    ]
    available = [c for c in export_cols if c in recommendations.columns]
    for _, row in recommendations[available].iterrows():
        report["recommendations"].append(row.to_dict())

    if explanation:
        report["shap_explanation"] = {
            "base_value": float(explanation["base_value"]),
            "contributions": explanation["contribution_table"][
                ["Feature", "SHAP_Value", "Contribution"]
            ].to_dict(orient="records"),
            "engineering_explanation": explanation["engineering_explanation"],
        }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("JSON report saved: %s", filepath)
    return str(filepath)


# ---------------------------------------------------------------------------
# PDF Export
# ---------------------------------------------------------------------------


def _export_pdf(
    results: Dict[str, Any], output_path: Path, timestamp: str
) -> str:
    """Export report as PDF using matplotlib for rendering.

    Uses matplotlib text rendering as a lightweight PDF solution
    that doesn't require external dependencies like reportlab.
    """
    filepath = output_path / f"recommendations_{timestamp}.pdf"

    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt

        constraints = results["constraints"]
        recommendations = results["recommendations"]
        explanation = results.get("explanation")

        with PdfPages(str(filepath)) as pdf:
            # Page 1: Title and Input Parameters
            fig, ax = plt.subplots(figsize=(8.5, 11))
            ax.axis("off")

            title_text = "AI Concrete Mix Recommendation Report"
            ax.text(0.5, 0.95, title_text, ha="center", fontsize=16,
                    fontweight="bold", transform=ax.transAxes)
            ax.text(0.5, 0.91, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    ha="center", fontsize=10, transform=ax.transAxes)

            params_text = (
                f"Input Parameters:\n"
                f"  Target Strength:      {constraints.target_strength} MPa\n"
                f"  Curing Age:           {constraints.curing_age} days\n"
                f"  Max Replacement:      {constraints.max_replacement_pct}%\n"
                f"  W/C Ratio:            {constraints.wc_ratio or 'Auto-search'}\n"
                f"  Max Error:            ±{constraints.max_error} MPa\n"
                f"  Candidates Evaluated: {results['candidates_count']}\n"
            )
            ax.text(0.05, 0.80, params_text, fontsize=10,
                    fontfamily="monospace", verticalalignment="top",
                    transform=ax.transAxes)

            # Recommendations table
            ax.text(0.05, 0.60, "Top Recommendations:", fontsize=12,
                    fontweight="bold", transform=ax.transAxes)

            table_text = ""
            export_cols = ["Rank", "Replacement_Percentage", "Water_Cement_Ratio",
                          "Predicted_Strength", "Prediction_Error", "Score"]
            available = [c for c in export_cols if c in recommendations.columns]
            header = f"{'Rank':>4} {'FA%':>6} {'W/C':>6} {'Strength':>10} {'Error':>8} {'Score':>7}\n"
            table_text += header
            table_text += "─" * 48 + "\n"

            for _, row in recommendations[available].iterrows():
                line = (
                    f"{int(row.get('Rank', 0)):>4} "
                    f"{row.get('Replacement_Percentage', 0):>5.1f}% "
                    f"{row.get('Water_Cement_Ratio', 0):>5.3f} "
                    f"{row.get('Predicted_Strength', 0):>8.2f} MPa "
                    f"±{row.get('Prediction_Error', 0):>5.3f} "
                    f"{row.get('Score', 0):>6.4f}\n"
                )
                table_text += line

            ax.text(0.05, 0.55, table_text, fontsize=9,
                    fontfamily="monospace", verticalalignment="top",
                    transform=ax.transAxes)

            pdf.savefig(fig)
            plt.close(fig)

            # Page 2: SHAP Explanation
            if explanation:
                fig2, ax2 = plt.subplots(figsize=(8.5, 11))
                ax2.axis("off")

                ax2.text(0.5, 0.95, "SHAP Feature Contributions",
                        ha="center", fontsize=14, fontweight="bold",
                        transform=ax2.transAxes)

                contrib_table = explanation["contribution_table"]
                contrib_text = f"{'Feature':<25} {'Contribution':>15}\n"
                contrib_text += "─" * 42 + "\n"
                for _, row in contrib_table.iterrows():
                    contrib_text += f"{row['Feature']:<25} {row['Contribution']:>15}\n"

                ax2.text(0.05, 0.85, contrib_text, fontsize=10,
                        fontfamily="monospace", verticalalignment="top",
                        transform=ax2.transAxes)

                # Engineering explanation
                ax2.text(0.05, 0.55, "Engineering Interpretation:",
                        fontsize=12, fontweight="bold",
                        transform=ax2.transAxes)

                eng_text = explanation["engineering_explanation"]
                # Wrap text for PDF
                wrapped = _wrap_text(eng_text, max_width=85)
                ax2.text(0.05, 0.50, wrapped, fontsize=9,
                        fontfamily="serif", verticalalignment="top",
                        transform=ax2.transAxes, wrap=True)

                pdf.savefig(fig2)
                plt.close(fig2)

    except Exception as exc:
        logger.error("PDF generation failed: %s", exc)
        # Write a text fallback
        filepath = output_path / f"recommendations_{timestamp}.txt"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("PDF generation failed. See JSON/Excel reports.\n")
        return str(filepath)

    logger.info("PDF report saved: %s", filepath)
    return str(filepath)


def _wrap_text(text: str, max_width: int = 80) -> str:
    """Simple word-wrap for long text."""
    import textwrap
    return textwrap.fill(text, width=max_width)
