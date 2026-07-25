"""
Explainability package for tree-based regression models.

Provides SHAP-based explanations, Partial Dependence Plots, Individual
Conditional Expectation curves, and permutation feature importance with
publication-quality visualizations.
"""

from src.explainability.importance import (
    combined_feature_ranking,
    compute_permutation_importance,
    get_model_feature_importance,
    plot_permutation_importance,
)
from src.explainability.pdp import (
    plot_ice,
    plot_pdp,
    plot_pdp_grid,
)
from src.explainability.shap_explainer import (
    compute_shap_values,
    plot_shap_bar,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_interaction,
    plot_shap_summary,
    shap_feature_importance,
)

__all__ = [
    # SHAP
    "compute_shap_values",
    "shap_feature_importance",
    "plot_shap_summary",
    "plot_shap_beeswarm",
    "plot_shap_bar",
    "plot_shap_dependence",
    "plot_shap_interaction",
    # PDP / ICE
    "plot_pdp",
    "plot_pdp_grid",
    "plot_ice",
    # Permutation Importance
    "compute_permutation_importance",
    "plot_permutation_importance",
    # Ranking helpers
    "combined_feature_ranking",
    "get_model_feature_importance",
]
