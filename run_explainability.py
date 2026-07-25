"""
Generate SHAP explainability plots for the best trained model.

Usage:
    python run_explainability.py
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

import pandas as pd
from src.modeling import load_model
from src.modeling.preprocessing import prepare_data
from src.explainability import (
    compute_shap_values,
    plot_shap_summary,
    plot_shap_bar,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_pdp_grid,
    plot_ice,
    plot_permutation_importance,
    compute_permutation_importance,
    shap_feature_importance,
)

# Setup
Path("figures").mkdir(exist_ok=True)
df = pd.read_csv("data/processed/cleaned_concrete_data.csv")
model = load_model("best_model")
_, X_test, _, y_test = prepare_data(df)

print("=" * 60)
print("GENERATING EXPLAINABILITY PLOTS")
print("=" * 60)

# SHAP values
print("\nComputing SHAP values...")
shap_vals = compute_shap_values(model, X_test)

# SHAP plots
print("Generating SHAP plots...")
plot_shap_summary(shap_vals, output_path="figures/shap_summary.png")
print("  Saved: figures/shap_summary.png")

plot_shap_bar(shap_vals, output_path="figures/shap_bar.png")
print("  Saved: figures/shap_bar.png")

plot_shap_beeswarm(shap_vals, output_path="figures/shap_beeswarm.png")
print("  Saved: figures/shap_beeswarm.png")

# Dependence plots
for feature in ["Replacement_Percentage", "Water_Cement_Ratio", "Age"]:
    fname = f"figures/shap_dependence_{feature.lower()}.png"
    plot_shap_dependence(shap_vals, feature, output_path=fname)
    print(f"  Saved: {fname}")

# PDP grid
print("\nGenerating PDP plots...")
plot_pdp_grid(model, X_test, output_path="figures/pdp_grid.png")
print("  Saved: figures/pdp_grid.png")

# ICE plots
for feature in ["Replacement_Percentage", "Water_Cement_Ratio", "Age"]:
    fname = f"figures/ice_{feature.lower()}.png"
    plot_ice(model, X_test, feature, output_path=fname)
    print(f"  Saved: {fname}")

# Permutation importance
print("\nComputing permutation importance...")
plot_permutation_importance(model, X_test, y_test, output_path="figures/perm_importance.png")
print("  Saved: figures/perm_importance.png")

# Print feature importance ranking
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE RANKING")
print("=" * 60)
importance = shap_feature_importance(shap_vals)
print(importance.to_string(index=False))

perm = compute_permutation_importance(model, X_test, y_test)
print("\nPermutation Importance:")
print(perm.to_string(index=False))

print("\n" + "=" * 60)
print("DONE. All plots saved to figures/")
print("=" * 60)
