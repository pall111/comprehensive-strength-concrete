"""
SHAP-based explanation for the best recommendation.

Generates local explanations (waterfall, force plot, contribution table)
and dynamic engineering interpretations for the top recommended mix.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# Output directory for SHAP plots
SHAP_OUTPUT_DIR: str = "outputs/recommendations/shap"

# Feature display names
FEATURE_DISPLAY: Dict[str, str] = {
    "Replacement_Percentage": "WFS Replacement",
    "Water_Cement_Ratio": "Water Cement Ratio",
    "Age": "Curing Age",
}


def explain_recommendation(
    model: Any,
    recommendation: pd.Series,
    feature_names: List[str],
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate full SHAP explanation for the best recommendation.

    Parameters
    ----------
    model : estimator
        Trained model or sklearn Pipeline.
    recommendation : pd.Series
        The best recommended mix (single row).
    feature_names : list of str
        Feature column names.
    output_dir : str, optional
        Directory to save SHAP plots.

    Returns
    -------
    dict
        Keys:
        - shap_values: raw SHAP values array
        - base_value: expected value
        - contribution_table: pd.DataFrame
        - engineering_explanation: str
        - waterfall_path: str
        - force_path: str
    """
    if output_dir is None:
        output_dir = SHAP_OUTPUT_DIR

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract model and transform features
    estimator = _extract_estimator(model)
    X_single = pd.DataFrame([recommendation[feature_names]])
    X_transformed = _transform_features(model, X_single)

    # Compute SHAP values
    explainer = shap.TreeExplainer(estimator)
    shap_explanation = explainer(X_transformed)

    shap_vals = shap_explanation.values[0]
    base_val = float(shap_explanation.base_values[0])

    # Build contribution table
    contribution_table = _build_contribution_table(
        shap_vals, feature_names
    )

    # Generate waterfall plot
    waterfall_path = str(output_path / "waterfall_plot.png")
    _plot_waterfall(shap_explanation[0], feature_names, waterfall_path)

    # Generate force plot
    force_path = str(output_path / "force_plot.png")
    _plot_force(
        base_val, shap_vals, feature_names,
        X_single.values[0], force_path,
    )

    # Generate engineering explanation
    engineering_explanation = _generate_engineering_explanation(
        shap_vals, feature_names, recommendation
    )

    logger.info("SHAP explanation generated. Saved to: %s", output_dir)

    return {
        "shap_values": shap_vals,
        "base_value": base_val,
        "contribution_table": contribution_table,
        "engineering_explanation": engineering_explanation,
        "waterfall_path": waterfall_path,
        "force_path": force_path,
    }


# ---------------------------------------------------------------------------
# Contribution table
# ---------------------------------------------------------------------------


def _build_contribution_table(
    shap_vals: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    """Build a formatted contribution table from SHAP values."""
    table = pd.DataFrame({
        "Feature": [FEATURE_DISPLAY.get(f, f) for f in feature_names],
        "SHAP_Value": shap_vals,
        "Contribution": [
            f"+{v:.2f} MPa" if v >= 0 else f"{v:.2f} MPa"
            for v in shap_vals
        ],
        "Direction": ["Positive" if v >= 0 else "Negative" for v in shap_vals],
    })
    table = table.sort_values("SHAP_Value", ascending=False, key=abs).reset_index(drop=True)
    return table


# ---------------------------------------------------------------------------
# Waterfall plot
# ---------------------------------------------------------------------------


def _plot_waterfall(
    shap_exp: shap.Explanation,
    feature_names: List[str],
    output_path: str,
) -> None:
    """Generate and save a SHAP waterfall plot."""
    plt.figure(figsize=(10, 6))
    shap_exp.feature_names = [FEATURE_DISPLAY.get(f, f) for f in feature_names]
    shap.plots.waterfall(shap_exp, show=False)
    plt.title("SHAP Waterfall: Best Recommendation", fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Waterfall plot saved: %s", output_path)


# ---------------------------------------------------------------------------
# Force plot
# ---------------------------------------------------------------------------


def _plot_force(
    base_value: float,
    shap_vals: np.ndarray,
    feature_names: List[str],
    feature_values: np.ndarray,
    output_path: str,
) -> None:
    """Generate and save a SHAP force plot."""
    display_names = [FEATURE_DISPLAY.get(f, f) for f in feature_names]

    force_plot = shap.force_plot(
        base_value,
        shap_vals,
        features=feature_values,
        feature_names=display_names,
        matplotlib=True,
        show=False,
    )
    plt.title("SHAP Force Plot: Best Recommendation", fontsize=11, y=1.05)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Force plot saved: %s", output_path)


# ---------------------------------------------------------------------------
# Engineering explanation
# ---------------------------------------------------------------------------


def _generate_engineering_explanation(
    shap_vals: np.ndarray,
    feature_names: List[str],
    recommendation: pd.Series,
) -> str:
    """Dynamically generate an engineering interpretation from SHAP values."""
    # Map feature names to SHAP values and recommended values
    contributions = {}
    for name, shap_val in zip(feature_names, shap_vals):
        contributions[name] = {
            "shap": float(shap_val),
            "value": float(recommendation[name]),
            "display": FEATURE_DISPLAY.get(name, name),
        }

    # Sort by absolute contribution
    sorted_features = sorted(
        contributions.items(), key=lambda x: abs(x[1]["shap"]), reverse=True
    )

    paragraphs = []

    # Overall summary
    total_positive = sum(v["shap"] for _, v in sorted_features if v["shap"] > 0)
    total_negative = sum(v["shap"] for _, v in sorted_features if v["shap"] < 0)
    paragraphs.append(
        f"The model's prediction is driven by a net positive contribution of "
        f"{total_positive:+.2f} MPa and a net negative contribution of "
        f"{total_negative:+.2f} MPa from the input features."
    )

    # Feature-by-feature explanation
    for feat_key, info in sorted_features:
        name = info["display"]
        shap_val = info["shap"]
        feat_val = info["value"]

        if feat_key == "Replacement_Percentage":
            if shap_val > 0:
                paragraphs.append(
                    f"The model recommends approximately {feat_val:.1f}% Waste Foundry Sand (WFS) "
                    f"replacement because SHAP indicates that this replacement level "
                    f"contributes positively ({shap_val:+.2f} MPa) to compressive "
                    f"strength while maintaining sustainable utilization of waste material. "
                    f"Increasing WFS beyond this level causes the marginal "
                    f"contribution to become negative."
                )
            else:
                paragraphs.append(
                    f"At {feat_val:.1f}% WFS replacement, SHAP shows a negative "
                    f"contribution ({shap_val:+.2f} MPa), suggesting that this level "
                    f"slightly reduces strength compared to the baseline. However, "
                    f"this is offset by sustainability benefits of waste utilization."
                )

        elif feat_key == "Water_Cement_Ratio":
            if shap_val < 0:
                paragraphs.append(
                    f"The water-cement ratio of {feat_val:.3f} has a negative SHAP "
                    f"contribution ({shap_val:+.2f} MPa). Lower W/C ratios generally "
                    f"improve strength; the current value represents a balance between "
                    f"workability and mechanical performance."
                )
            else:
                paragraphs.append(
                    f"The water-cement ratio of {feat_val:.3f} contributes positively "
                    f"({shap_val:+.2f} MPa) to the prediction, indicating this ratio "
                    f"is within an optimal range for the given mix composition."
                )

        elif feat_key == "Age":
            if shap_val > 0:
                paragraphs.append(
                    f"The curing age of {int(feat_val)} days contributes "
                    f"{shap_val:+.2f} MPa, reflecting the expected strength gain "
                    f"due to continued cement hydration over time."
                )
            else:
                paragraphs.append(
                    f"At {int(feat_val)} days of curing, the age contribution is "
                    f"{shap_val:+.2f} MPa. Earlier ages naturally show lower strength "
                    f"development compared to longer curing periods."
                )

    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_estimator(model: Any) -> Any:
    """Extract underlying estimator from a Pipeline."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        if "model" in model.named_steps:
            return model.named_steps["model"]
        return model.steps[-1][1]
    return model


def _transform_features(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Apply preprocessing from pipeline."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        preprocessor_steps = model[:-1]
        if hasattr(preprocessor_steps, "transform"):
            return preprocessor_steps.transform(X)
    return X.values if hasattr(X, "values") else np.asarray(X)
