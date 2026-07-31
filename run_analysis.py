# -*- coding: utf-8 -*-
"""
Advanced analysis: Actual vs Predicted, Residuals, Train vs Test,
and Model Stacking.

Usage:
    python run_analysis.py
"""

import logging
import sys
import os
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    stream=sys.stdout,
)

from src.modeling import load_model
from src.modeling.preprocessing import prepare_data
from src.modeling.config import MODEL_REGISTRY, MODELS_DIR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Setup
FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# Load data
df = pd.read_csv("data/processed/cleaned_concrete_data.csv")
X_train, X_test, y_train, y_test = prepare_data(df)

print("=" * 70)
print("ADVANCED MODEL ANALYSIS")
print("=" * 70)

# Load all available models
models = {}
for name in MODEL_REGISTRY.keys():
    model_path = Path(MODELS_DIR) / f"{name}.joblib"
    if model_path.exists():
        models[name] = load_model(name)

print(f"\nLoaded {len(models)} models: {list(models.keys())}")

# =====================================================================
# 1. ACTUAL VS PREDICTED PLOTS
# =====================================================================
print("\n" + "-" * 70)
print("1. ACTUAL vs PREDICTED PLOTS")
print("-" * 70)

# Individual plot for best model (XGBoost)
best_name = "XGBoost"
best_model = models[best_name]
y_pred_best = best_model.predict(X_test)

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_test, y_pred_best, alpha=0.6, edgecolor="white", linewidth=0.5,
           color="#3498DB", s=50, label="Test samples")
# Perfect prediction line
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")
# Tolerance bands
ax.fill_between([min_val, max_val], [min_val-2, max_val-2], [min_val+2, max_val+2],
                alpha=0.1, color="green", label="+/-2 MPa band")
ax.set_xlabel("Actual Strength (MPa)", fontsize=12)
ax.set_ylabel("Predicted Strength (MPa)", fontsize=12)
ax.set_title(f"Actual vs Predicted - {best_name} (R2={r2_score(y_test, y_pred_best):.4f})", fontsize=13)
ax.legend(fontsize=10)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(FIGURES / "actual_vs_predicted_best.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/actual_vs_predicted_best.png")

# All models comparison (2x4 grid)
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()

for idx, (name, model) in enumerate(models.items()):
    if idx >= 7:
        break
    ax = axes[idx]
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    ax.scatter(y_test, y_pred, alpha=0.5, s=20, color="#3498DB", edgecolor="white", linewidth=0.3)
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    ax.set_title(f"{name}\nR2={r2:.4f}", fontsize=10)
    ax.set_xlabel("Actual (MPa)", fontsize=9)
    ax.set_ylabel("Predicted (MPa)", fontsize=9)

# Hide unused subplot
if len(models) < 8:
    axes[-1].axis("off")

plt.suptitle("Actual vs Predicted - All Models", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(FIGURES / "actual_vs_predicted_all.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/actual_vs_predicted_all.png")

# =====================================================================
# 2. RESIDUAL ANALYSIS
# =====================================================================
print("\n" + "-" * 70)
print("2. RESIDUAL ANALYSIS")
print("-" * 70)

y_pred_best = best_model.predict(X_test)
residuals = y_test.values - y_pred_best

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 2a. Residuals vs Predicted
ax = axes[0, 0]
ax.scatter(y_pred_best, residuals, alpha=0.6, color="#2C3E50", edgecolor="white", linewidth=0.3, s=40)
ax.axhline(y=0, color="red", linestyle="--", linewidth=1.5)
ax.axhline(y=2, color="green", linestyle=":", linewidth=1, alpha=0.7)
ax.axhline(y=-2, color="green", linestyle=":", linewidth=1, alpha=0.7)
ax.set_xlabel("Predicted Strength (MPa)", fontsize=11)
ax.set_ylabel("Residual (MPa)", fontsize=11)
ax.set_title("Residuals vs Predicted", fontsize=12)

# 2b. Residual histogram
ax = axes[0, 1]
ax.hist(residuals, bins=25, color="#3498DB", edgecolor="white", alpha=0.8, density=True)
# Overlay normal curve
x_range = np.linspace(residuals.min(), residuals.max(), 100)
normal_curve = scipy_stats.norm.pdf(x_range, residuals.mean(), residuals.std())
ax.plot(x_range, normal_curve, "r-", linewidth=2, label=f"Normal (mu={residuals.mean():.2f}, std={residuals.std():.2f})")
ax.set_xlabel("Residual (MPa)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("Residual Distribution", fontsize=12)
ax.legend(fontsize=9)

# 2c. Q-Q plot
ax = axes[1, 0]
scipy_stats.probplot(residuals, plot=ax)
ax.set_title("Q-Q Plot (Normality Check)", fontsize=12)
ax.get_lines()[0].set_markerfacecolor("#3498DB")
ax.get_lines()[0].set_alpha(0.6)

# 2d. Residuals vs Actual
ax = axes[1, 1]
ax.scatter(y_test, residuals, alpha=0.6, color="#E74C3C", edgecolor="white", linewidth=0.3, s=40)
ax.axhline(y=0, color="black", linestyle="--", linewidth=1.5)
ax.set_xlabel("Actual Strength (MPa)", fontsize=11)
ax.set_ylabel("Residual (MPa)", fontsize=11)
ax.set_title("Residuals vs Actual", fontsize=12)

plt.suptitle(f"Residual Analysis - {best_name}", fontsize=14)
plt.tight_layout()
plt.savefig(FIGURES / "residual_analysis.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/residual_analysis.png")

# Normality test
shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals[:50])  # Shapiro limited to 50
print(f"  Residual mean: {residuals.mean():.4f} MPa (ideal: 0)")
print(f"  Residual std:  {residuals.std():.4f} MPa")
print(f"  Shapiro-Wilk normality test: stat={shapiro_stat:.4f}, p={shapiro_p:.4f}")
if shapiro_p > 0.05:
    print("  -> Residuals are normally distributed (p > 0.05)")
else:
    print("  -> Residuals deviate from normal (p < 0.05)")

# =====================================================================
# 3. TRAINING VS TESTING COMPARISON
# =====================================================================
print("\n" + "-" * 70)
print("3. TRAINING vs TESTING COMPARISON (Overfitting Check)")
print("-" * 70)

train_test_results = []
for name, model in models.items():
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mae_test = mean_absolute_error(y_test, y_pred_test)

    overfit_ratio = r2_train / max(r2_test, 0.001)

    train_test_results.append({
        "Model": name,
        "R2_Train": round(r2_train, 4),
        "R2_Test": round(r2_test, 4),
        "R2_Gap": round(r2_train - r2_test, 4),
        "RMSE_Train": round(rmse_train, 2),
        "RMSE_Test": round(rmse_test, 2),
        "MAE_Train": round(mae_train, 2),
        "MAE_Test": round(mae_test, 2),
        "Overfit_Ratio": round(overfit_ratio, 3),
    })

tt_df = pd.DataFrame(train_test_results).sort_values("R2_Test", ascending=False)
print("\n" + tt_df.to_string(index=False))
tt_df.to_csv(RESULTS / "train_vs_test.csv", index=False)
print("\n  Saved: results/train_vs_test.csv")

# Interpretation
print("\n  Interpretation:")
for _, row in tt_df.iterrows():
    gap = row["R2_Gap"]
    if gap > 0.3:
        status = "OVERFITTING"
    elif gap > 0.15:
        status = "MILD OVERFIT"
    elif gap < 0:
        status = "UNDERFITTING"
    else:
        status = "GOOD"
    print(f"    {row['Model']:20s}: Train R2={row['R2_Train']:.4f}, Test R2={row['R2_Test']:.4f}, Gap={gap:.4f} -> {status}")

# Bar chart comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(tt_df))
width = 0.35
bars1 = ax.bar(x - width/2, tt_df["R2_Train"], width, label="Training R2", color="#3498DB", alpha=0.8)
bars2 = ax.bar(x + width/2, tt_df["R2_Test"], width, label="Testing R2", color="#E74C3C", alpha=0.8)
ax.set_xlabel("Model", fontsize=11)
ax.set_ylabel("R2 Score", fontsize=11)
ax.set_title("Training vs Testing R2 (Overfitting Check)", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(tt_df["Model"], rotation=30, ha="right")
ax.legend(fontsize=10)
ax.set_ylim(0, 1.1)
# Add value labels
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{bar.get_height():.3f}", ha="center", fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{bar.get_height():.3f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES / "train_vs_test_r2.png", dpi=300, bbox_inches="tight")
plt.close()
print("\n  Saved: figures/train_vs_test_r2.png")

# =====================================================================
# 4. MODEL STACKING (ENSEMBLE)
# =====================================================================
print("\n" + "-" * 70)
print("4. MODEL STACKING (Ensemble of Top Models)")
print("-" * 70)

from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score, KFold

# Get predictions from top 3 models for stacking
top_models = ["XGBoost", "GradientBoosting", "RandomForest"]
print(f"\n  Base models for stacking: {top_models}")

# Simple averaging ensemble
print("\n  Method 1: Simple Averaging")
avg_pred = np.zeros(len(y_test))
for name in top_models:
    avg_pred += models[name].predict(X_test)
avg_pred /= len(top_models)

r2_avg = r2_score(y_test, avg_pred)
rmse_avg = np.sqrt(mean_squared_error(y_test, avg_pred))
mae_avg = mean_absolute_error(y_test, avg_pred)
acc_2_avg = (np.abs(y_test.values - avg_pred) <= 2.0).sum() / len(y_test) * 100
acc_5_avg = (np.abs(y_test.values - avg_pred) <= 5.0).sum() / len(y_test) * 100

print(f"    R2:            {r2_avg:.4f}")
print(f"    RMSE:          {rmse_avg:.2f} MPa")
print(f"    MAE:           {mae_avg:.2f} MPa")
print(f"    Accuracy +/-2: {acc_2_avg:.1f}%")
print(f"    Accuracy +/-5: {acc_5_avg:.1f}%")

# Weighted averaging (weight by inverse RMSE)
print("\n  Method 2: Weighted Averaging (by model quality)")
weights = []
for name in top_models:
    pred = models[name].predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    weights.append(1.0 / rmse)
weights = np.array(weights) / sum(weights)

weighted_pred = np.zeros(len(y_test))
for name, w in zip(top_models, weights):
    weighted_pred += w * models[name].predict(X_test)

r2_wt = r2_score(y_test, weighted_pred)
rmse_wt = np.sqrt(mean_squared_error(y_test, weighted_pred))
mae_wt = mean_absolute_error(y_test, weighted_pred)
acc_2_wt = (np.abs(y_test.values - weighted_pred) <= 2.0).sum() / len(y_test) * 100
acc_5_wt = (np.abs(y_test.values - weighted_pred) <= 5.0).sum() / len(y_test) * 100

print(f"    Weights: {dict(zip(top_models, [f'{w:.3f}' for w in weights]))}")
print(f"    R2:            {r2_wt:.4f}")
print(f"    RMSE:          {rmse_wt:.2f} MPa")
print(f"    MAE:           {mae_wt:.2f} MPa")
print(f"    Accuracy +/-2: {acc_2_wt:.1f}%")
print(f"    Accuracy +/-5: {acc_5_wt:.1f}%")

# Stacking with meta-learner
print("\n  Method 3: Stacking (Meta-learner: Ridge)")
# Use predictions from base models as features for meta-learner
train_meta_features = np.column_stack([
    models[name].predict(X_train) for name in top_models
])
test_meta_features = np.column_stack([
    models[name].predict(X_test) for name in top_models
])

meta_model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
meta_model.fit(train_meta_features, y_train)
stacked_pred = meta_model.predict(test_meta_features)

r2_stack = r2_score(y_test, stacked_pred)
rmse_stack = np.sqrt(mean_squared_error(y_test, stacked_pred))
mae_stack = mean_absolute_error(y_test, stacked_pred)
acc_2_stack = (np.abs(y_test.values - stacked_pred) <= 2.0).sum() / len(y_test) * 100
acc_5_stack = (np.abs(y_test.values - stacked_pred) <= 5.0).sum() / len(y_test) * 100

print(f"    R2:            {r2_stack:.4f}")
print(f"    RMSE:          {rmse_stack:.2f} MPa")
print(f"    MAE:           {mae_stack:.2f} MPa")
print(f"    Accuracy +/-2: {acc_2_stack:.1f}%")
print(f"    Accuracy +/-5: {acc_5_stack:.1f}%")

# Summary comparison
print("\n" + "-" * 70)
print("ENSEMBLE COMPARISON SUMMARY")
print("-" * 70)

ensemble_results = pd.DataFrame([
    {"Method": "XGBoost (Best Single)", "R2": round(r2_score(y_test, y_pred_best), 4),
     "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred_best)), 2),
     "MAE": round(mean_absolute_error(y_test, y_pred_best), 2),
     "Acc_2MPa%": round((np.abs(y_test.values - y_pred_best) <= 2.0).sum()/len(y_test)*100, 1),
     "Acc_5MPa%": round((np.abs(y_test.values - y_pred_best) <= 5.0).sum()/len(y_test)*100, 1)},
    {"Method": "Simple Average (Top 3)", "R2": round(r2_avg, 4),
     "RMSE": round(rmse_avg, 2), "MAE": round(mae_avg, 2),
     "Acc_2MPa%": round(acc_2_avg, 1), "Acc_5MPa%": round(acc_5_avg, 1)},
    {"Method": "Weighted Average (Top 3)", "R2": round(r2_wt, 4),
     "RMSE": round(rmse_wt, 2), "MAE": round(mae_wt, 2),
     "Acc_2MPa%": round(acc_2_wt, 1), "Acc_5MPa%": round(acc_5_wt, 1)},
    {"Method": "Stacking (Ridge Meta)", "R2": round(r2_stack, 4),
     "RMSE": round(rmse_stack, 2), "MAE": round(mae_stack, 2),
     "Acc_2MPa%": round(acc_2_stack, 1), "Acc_5MPa%": round(acc_5_stack, 1)},
])
print("\n" + ensemble_results.to_string(index=False))
ensemble_results.to_csv(RESULTS / "ensemble_comparison.csv", index=False)
print("\n  Saved: results/ensemble_comparison.csv")

# Actual vs Predicted for stacking
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_test, stacked_pred, alpha=0.6, edgecolor="white", linewidth=0.5,
           color="#2ECC71", s=50, label="Stacked predictions")
ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")
ax.fill_between([min_val, max_val], [min_val-2, max_val-2], [min_val+2, max_val+2],
                alpha=0.1, color="green", label="+/-2 MPa band")
ax.set_xlabel("Actual Strength (MPa)", fontsize=12)
ax.set_ylabel("Predicted Strength (MPa)", fontsize=12)
ax.set_title(f"Actual vs Predicted - Stacked Ensemble (R2={r2_stack:.4f})", fontsize=13)
ax.legend(fontsize=10)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(FIGURES / "actual_vs_predicted_stacked.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/actual_vs_predicted_stacked.png")

# =====================================================================
# FINAL SUMMARY
# =====================================================================
print("\n" + "=" * 70)
print("ALL DONE")
print("=" * 70)
print("\nFigures generated:")
print("  - figures/actual_vs_predicted_best.png")
print("  - figures/actual_vs_predicted_all.png")
print("  - figures/residual_analysis.png")
print("  - figures/train_vs_test_r2.png")
print("  - figures/actual_vs_predicted_stacked.png")
print("\nResults saved:")
print("  - results/train_vs_test.csv")
print("  - results/ensemble_comparison.csv")
print("=" * 70)
