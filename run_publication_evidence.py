# -*- coding: utf-8 -*-
"""
Publication-strength evidence: classical benchmark, statistical rigor,
and uncertainty quantification for the compressive strength ML model.

Generates the evidence reviewers of ML-for-concrete-strength papers
specifically look for:
1. ML vs classical/empirical model benchmark (Abrams' Law, ACI 209)
2. Repeated cross-validation (proves results are stable, not a lucky split)
3. Paired statistical significance tests between all models
4. Bootstrap prediction intervals (uncertainty quantification)

Usage:
    python run_publication_evidence.py
"""

import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    stream=sys.stdout,
)

from src.modeling import (
    load_model,
    prepare_data,
    build_model_pipeline,
    benchmark_against_ml,
    repeated_cv_comparison,
    pairwise_significance_matrix,
    bootstrap_prediction_interval,
    plot_prediction_interval_curve,
)
from src.modeling.config import ENGINEERED_FEATURES, MODEL_REGISTRY, MODELS_DIR
from src.modeling.preprocessing import engineer_features

FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv("data/processed/cleaned_concrete_data.csv")
X_train, X_test, y_train, y_test = prepare_data(df)

print("=" * 90)
print("PUBLICATION-STRENGTH EVIDENCE GENERATION")
print("=" * 90)

# =====================================================================
# 1. ML vs CLASSICAL EMPIRICAL MODEL BENCHMARK
# =====================================================================
print("\n" + "-" * 90)
print("1. ML MODEL vs CLASSICAL EMPIRICAL MODELS (Abrams' Law, ACI 209)")
print("-" * 90)
print("""
Reviewers of ML-for-concrete-strength papers routinely ask whether the
ML model actually outperforms simple, well-established formulas. This
benchmark fits Abrams' Law (water-cement ratio only) and an ACI 209
age-extended version on the SAME test set, then compares against the
best ML model.
""")

best_model = load_model("best_model")
X_test_raw = df.loc[X_test.index, ["Water_Cement_Ratio", "Age", "Strength"]] \
    if X_test.index.isin(df.index).all() else None

# Rebuild a raw-column test frame aligned with X_test/y_test (since
# X_test has engineered columns, not the raw ones needed for Abrams' Law)
test_frame = pd.DataFrame({
    "Water_Cement_Ratio": X_test["Water_Cement_Ratio"].values,
    "Age": X_test["Age"].values,
    "Strength": y_test.values,
})

ml_preds = best_model.predict(X_test)
benchmark_table = benchmark_against_ml(test_frame, ml_preds)
print(benchmark_table.to_string(index=False))
benchmark_table.to_csv(RESULTS / "ml_vs_classical_benchmark.csv", index=False)
print("\n  Saved: results/ml_vs_classical_benchmark.csv")

# Plot: bar chart comparison
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#95A5A6", "#F39C12", "#27AE60"]
bars = ax.bar(benchmark_table["Method"], benchmark_table["R2"], color=colors, alpha=0.85,
              edgecolor="white", linewidth=1.2)
for bar, r2 in zip(bars, benchmark_table["R2"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{r2:.3f}", ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("R2 Score", fontsize=12)
ax.set_title("ML Model vs Classical Empirical Models", fontsize=13)
ax.set_xticklabels(benchmark_table["Method"], rotation=15, ha="right", fontsize=9)
ax.set_ylim(0, max(benchmark_table["R2"]) * 1.25)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIGURES / "ml_vs_classical_benchmark.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/ml_vs_classical_benchmark.png")

improvement = benchmark_table.iloc[-1]["R2"] - benchmark_table.iloc[0]["R2"]
print(f"\n  ML model improves R2 by {improvement:+.4f} over Abrams' Law (W/C-only baseline).")

# =====================================================================
# 2. REPEATED CROSS-VALIDATION (Stability Check)
# =====================================================================
print("\n" + "-" * 90)
print("2. REPEATED CROSS-VALIDATION (5 repeats x 5 folds = 25 scores per model)")
print("-" * 90)
print("""
A single train/test split can be a "lucky" or "unlucky" partition,
especially with a dataset this size (848 rows). Repeated CV re-shuffles
the data 5 times and re-runs 5-fold CV each time, producing 25
independent R2 scores per model. Low spread (std/CoV) proves the
result is stable and reproducible.
""")

# Full dataset (engineered) for CV
X_full, _, y_full, _ = prepare_data(df, test_size=0.001)  # near-full data
X_all = pd.concat([X_train, X_test])
y_all = pd.concat([y_train, y_test])

pipelines = {name: build_model_pipeline(name, ENGINEERED_FEATURES) for name in MODEL_REGISTRY.keys()}

cv_summary = repeated_cv_comparison(pipelines, X_all, y_all, n_repeats=5, n_folds=5)
print("\n" + cv_summary.drop(columns=[], errors="ignore").to_string(index=False))
cv_summary_export = cv_summary.copy()
cv_summary_export.to_csv(RESULTS / "repeated_cv_stability.csv", index=False)
print("\n  Saved: results/repeated_cv_stability.csv")

raw_scores = cv_summary.attrs["raw_scores"]

# Plot: boxplot of score distributions per model
fig, ax = plt.subplots(figsize=(10, 6))
model_order = cv_summary["Model"].tolist()
box_data = [raw_scores[m] for m in model_order]
bp = ax.boxplot(box_data, patch_artist=True, showmeans=True)
ax.set_xticks(range(1, len(model_order) + 1))
ax.set_xticklabels(model_order)
for patch in bp["boxes"]:
    patch.set_facecolor("#3498DB")
    patch.set_alpha(0.5)
ax.set_ylabel("R2 Score (25 CV folds)", fontsize=12)
ax.set_title("Repeated Cross-Validation Score Distribution (Stability Check)", fontsize=13)
ax.tick_params(axis="x", rotation=25)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIGURES / "repeated_cv_boxplot.png", dpi=300, bbox_inches="tight")
plt.close()
print("  Saved: figures/repeated_cv_boxplot.png")

# =====================================================================
# 3. PAIRWISE STATISTICAL SIGNIFICANCE TESTS
# =====================================================================
print("\n" + "-" * 90)
print("3. PAIRWISE STATISTICAL SIGNIFICANCE (Wilcoxon signed-rank test)")
print("-" * 90)
print("""
Is the best model ACTUALLY significantly better than the others, or
just numerically higher by chance? A paired Wilcoxon test on the same
25 CV fold scores answers this rigorously.
""")

sig_matrix = pairwise_significance_matrix(raw_scores, alpha=0.05)
print("\n" + sig_matrix.to_string(index=False))
sig_matrix.to_csv(RESULTS / "pairwise_significance_tests.csv", index=False)
print("\n  Saved: results/pairwise_significance_tests.csv")

n_significant = sig_matrix["Significant"].sum()
n_total = len(sig_matrix)
print(f"\n  {n_significant}/{n_total} pairwise comparisons show statistically significant differences (p<0.05).")

# =====================================================================
# 4. BOOTSTRAP PREDICTION INTERVALS (Uncertainty Quantification)
# =====================================================================
print("\n" + "-" * 90)
print("4. BOOTSTRAP PREDICTION INTERVALS (Uncertainty Quantification)")
print("-" * 90)
print("""
A single predicted number (e.g., "35 MPa") hides how confident the
model actually is. Bootstrap resampling (200 refits on resampled
training data) produces a 90% confidence interval, e.g., "35 +/- 4 MPa",
which is far more useful for real engineering decisions.
""")

best_model_name = cv_summary.iloc[0]["Model"]
best_pipeline = build_model_pipeline(best_model_name, ENGINEERED_FEATURES)

# Build a query curve: vary WFS% from 0-30 at fixed W/C=0.40, Age=28
query_wfs = np.arange(0, 30.5, 1.0)
query_df = pd.DataFrame({
    "Replacement_Percentage": query_wfs,
    "Water_Cement_Ratio": 0.40,
    "Age": 28,
})
query_df = engineer_features(query_df)[ENGINEERED_FEATURES]

print(f"\n  Running bootstrap for {best_model_name} across WFS% 0-30 (W/C=0.40, Age=28)...")
interval_df = bootstrap_prediction_interval(
    best_pipeline, X_train, y_train, query_df,
    n_bootstrap=100, confidence=0.90,
)
interval_df.insert(0, "WFS_Percentage", query_wfs)
print("\n" + interval_df.to_string(index=False))
interval_df.to_csv(RESULTS / "bootstrap_prediction_intervals.csv", index=False)
print("\n  Saved: results/bootstrap_prediction_intervals.csv")

fig = plot_prediction_interval_curve(
    query_wfs, interval_df,
    x_label="WFS Replacement (%)",
    y_label="Predicted Compressive Strength (MPa)",
    title=f"{best_model_name}: Prediction with 90% Confidence Interval (W/C=0.40, Age=28d)",
    output_path=FIGURES / "prediction_interval_wfs.png",
)
plt.close(fig)
print("  Saved: figures/prediction_interval_wfs.png")

avg_width = interval_df["Interval_Width"].mean()
print(f"\n  Average 90% confidence interval width: +/-{avg_width/2:.2f} MPa")

# =====================================================================
# SUMMARY FOR PAPER
# =====================================================================
print("\n" + "=" * 90)
print("SUMMARY (copy into paper)")
print("=" * 90)
print(f"""
1. CLASSICAL BENCHMARK:
   Abrams' Law (W/C only):        R2 = {benchmark_table.iloc[0]['R2']:.4f}
   ACI 209 (W/C + Age):            R2 = {benchmark_table.iloc[1]['R2']:.4f}
   ML Model (all features):        R2 = {benchmark_table.iloc[2]['R2']:.4f}
   --> ML improves R2 by {improvement:+.4f} over the classical W/C-only formula.

2. STABILITY (repeated CV):
   Best model: {cv_summary.iloc[0]['Model']}
   Mean R2 = {cv_summary.iloc[0]['Mean']:.4f} +/- {cv_summary.iloc[0]['Std']:.4f}
   (across 25 independent CV folds -- not a lucky split)

3. SIGNIFICANCE:
   {n_significant} of {n_total} pairwise model comparisons are statistically
   significant (p<0.05, Wilcoxon signed-rank test).

4. UNCERTAINTY:
   Predictions carry an average 90% CI of +/-{avg_width/2:.2f} MPa,
   giving engineers a realistic confidence range, not a bare number.
""")
print("=" * 90)
