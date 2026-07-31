"""
Train and compare all ML models with feature engineering.

Usage:
    python run_models.py
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

import pandas as pd
from src.modeling import run_ml_pipeline

df = pd.read_csv("data/processed/cleaned_concrete_data.csv")
results = run_ml_pipeline(df, tune=True)

print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)
print(results["comparison_table"].to_string(index=False))

best = results["best_model"]
print(f"\n{'=' * 80}")
print(f"BEST MODEL: {best['model_name']}")
print(f"{'=' * 80}")
print(f"  R²:                 {best['metrics'].get('R2', 'N/A'):.4f}")
print(f"  RMSE:               {best['metrics'].get('RMSE', 'N/A'):.4f} MPa")
print(f"  MAE:                {best['metrics'].get('MAE', 'N/A'):.4f} MPa")
print(f"  MAPE:               {best['metrics'].get('MAPE', 'N/A'):.2f}%")
if 'Explained_Variance' in best['metrics']:
    print(f"  Explained Variance: {best['metrics']['Explained_Variance']:.4f}")
if 'Accuracy_2MPa' in best['metrics']:
    print(f"  Accuracy (±2 MPa):  {best['metrics']['Accuracy_2MPa']:.1f}%")
    print(f"  Accuracy (±3 MPa):  {best['metrics']['Accuracy_3MPa']:.1f}%")
    print(f"  Accuracy (±5 MPa):  {best['metrics']['Accuracy_5MPa']:.1f}%")
print(f"\nModels saved to: models/")
print(f"Comparison saved to: results/model_comparison.csv")
