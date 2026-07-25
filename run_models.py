"""
Train and compare all ML models.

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

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results["comparison_table"].to_string(index=False))
print(f"\nBest Model: {results['best_model']['model_name']}")
print(f"R²:   {results['best_model']['metrics']['R2']:.4f}")
print(f"RMSE: {results['best_model']['metrics']['RMSE']:.4f}")
print(f"MAE:  {results['best_model']['metrics']['MAE']:.4f}")
print(f"\nModels saved to: models/")
print(f"Comparison saved to: results/model_comparison.csv")
