# -*- coding: utf-8 -*-
"""
Generate comprehensive model evaluation metrics for all trained models.

Shows: R2, RMSE, MAE, MAPE, Explained Variance, Accuracy within tolerances,
Precision, Correlation, and Bias analysis.

Usage:
    python run_metrics.py
"""

import logging
import sys
import os
from pathlib import Path

# Fix Windows console encoding
os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    stream=sys.stdout,
)

from src.modeling import load_model
from src.modeling.preprocessing import prepare_data, engineer_features
from src.modeling.config import MODEL_REGISTRY, MODELS_DIR

# Load data
df = pd.read_csv("data/processed/cleaned_concrete_data.csv")
X_train, X_test, y_train, y_test = prepare_data(df)

print("=" * 90)
print("COMPREHENSIVE MODEL EVALUATION METRICS")
print("=" * 90)
print(f"\nTest set: {len(y_test)} samples")
print(f"Strength range: {y_test.min():.1f} to {y_test.max():.1f} MPa")
print(f"Strength mean: {y_test.mean():.2f} MPa, std: {y_test.std():.2f} MPa")

# Collect results for all models
all_results = []
model_names = list(MODEL_REGISTRY.keys())

for name in model_names:
    model_path = Path(MODELS_DIR) / f"{name}.joblib"
    if not model_path.exists():
        continue

    model = load_model(name)
    y_pred = model.predict(X_test)
    errors = y_test.values - y_pred
    abs_errors = np.abs(errors)

    # --- Core Regression Metrics ---
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, explained_variance_score
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs(errors[y_test.values != 0] / y_test.values[y_test.values != 0])) * 100
    evs = explained_variance_score(y_test, y_pred)

    # --- Accuracy (% predictions within tolerance) ---
    acc_1 = (abs_errors <= 1.0).sum() / len(abs_errors) * 100
    acc_2 = (abs_errors <= 2.0).sum() / len(abs_errors) * 100
    acc_3 = (abs_errors <= 3.0).sum() / len(abs_errors) * 100
    acc_5 = (abs_errors <= 5.0).sum() / len(abs_errors) * 100

    # --- Precision (within X% of actual value) ---
    relative_errors = abs_errors / np.maximum(y_test.values, 1e-6) * 100
    precision_5pct = (relative_errors <= 5.0).sum() / len(relative_errors) * 100
    precision_10pct = (relative_errors <= 10.0).sum() / len(relative_errors) * 100
    precision_15pct = (relative_errors <= 15.0).sum() / len(relative_errors) * 100

    # --- Correlation ---
    pearson_r, p_value = scipy_stats.pearsonr(y_test, y_pred)

    # --- Bias ---
    mean_error = np.mean(errors)
    max_error = np.max(abs_errors)

    # --- Within 1 std ---
    std_strength = y_test.std()
    within_1std = (abs_errors <= std_strength).sum() / len(abs_errors) * 100

    all_results.append({
        "Model": name,
        "R2": round(r2, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE%": round(mape, 2),
        "Expl.Var": round(evs, 4),
        "Pearson_r": round(pearson_r, 4),
        "p_value": f"{p_value:.2e}",
        "Bias": round(mean_error, 3),
        "MaxErr": round(max_error, 2),
        "Acc_1MPa%": round(acc_1, 1),
        "Acc_2MPa%": round(acc_2, 1),
        "Acc_3MPa%": round(acc_3, 1),
        "Acc_5MPa%": round(acc_5, 1),
        "Prec_5%": round(precision_5pct, 1),
        "Prec_10%": round(precision_10pct, 1),
        "Prec_15%": round(precision_15pct, 1),
        "Within_1std%": round(within_1std, 1),
    })

results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values("R2", ascending=False).reset_index(drop=True)

# Print detailed tables
print("\n" + "-" * 90)
print("TABLE 1: Core Regression Metrics")
print("-" * 90)
core_cols = ["Model", "R2", "RMSE", "MAE", "MAPE%", "Expl.Var"]
print(results_df[core_cols].to_string(index=False))

print("\n" + "-" * 90)
print("TABLE 2: Correlation & Bias Analysis")
print("-" * 90)
corr_cols = ["Model", "Pearson_r", "p_value", "Bias", "MaxErr"]
print(results_df[corr_cols].to_string(index=False))

print("\n" + "-" * 90)
print("TABLE 3: Accuracy (% predictions within +/-X MPa of actual)")
print("-" * 90)
acc_cols = ["Model", "Acc_1MPa%", "Acc_2MPa%", "Acc_3MPa%", "Acc_5MPa%"]
print(results_df[acc_cols].to_string(index=False))

print("\n" + "-" * 90)
print("TABLE 4: Precision (% predictions within +/-X% of actual value)")
print("-" * 90)
prec_cols = ["Model", "Prec_5%", "Prec_10%", "Prec_15%", "Within_1std%"]
print(results_df[prec_cols].to_string(index=False))

# Save to CSV
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)
results_df.to_csv(results_dir / "detailed_metrics.csv", index=False)

print("\n" + "-" * 90)
print("BEST MODEL SUMMARY")
print("-" * 90)
best = results_df.iloc[0]
print(f"\n  Model:              {best['Model']}")
print(f"  R2:                 {best['R2']}")
print(f"  RMSE:               {best['RMSE']} MPa")
print(f"  MAE:                {best['MAE']} MPa")
print(f"  MAPE:               {best['MAPE%']}%")
print(f"  Pearson r:          {best['Pearson_r']} (p={best['p_value']})")
print(f"  Accuracy +/-2 MPa:  {best['Acc_2MPa%']}%")
print(f"  Accuracy +/-3 MPa:  {best['Acc_3MPa%']}%")
print(f"  Accuracy +/-5 MPa:  {best['Acc_5MPa%']}%")
print(f"  Precision +/-10%:   {best['Prec_10%']}%")
print(f"  Precision +/-15%:   {best['Prec_15%']}%")

print(f"\nSaved: results/detailed_metrics.csv")
print("=" * 90)
