"""
Run the full preprocessing + EDA pipeline and save all outputs.

Usage:
    python run_eda.py

Outputs:
    - data/processed/cleaned_concrete_data.csv   (cleaned dataset)
    - figures/                                    (all EDA plots)
    - Console: statistics, summaries, outlier report
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures

import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

DATA_PATH = Path("data/processed/cleaned_concrete_data.csv")

# If cleaned data doesn't exist yet, run preprocessing first
if not DATA_PATH.exists():
    logger.info("Cleaned data not found. Running preprocessing pipeline...")
    from src.preprocessing import run_preprocessing_pipeline

    results = run_preprocessing_pipeline(
        filepath="data/raw/work_statistical_sampling_356_joint.xlsx",
        output_dir="data/processed",
    )
    df = results["dataframe"]
else:
    df = pd.read_csv(DATA_PATH)

logger.info("Dataset loaded: %d rows x %d columns", *df.shape)
print("\n" + "=" * 70)
print("DATASET PREVIEW")
print("=" * 70)
print(df.head(10).to_string())
print(f"\nShape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# 1. Descriptive Statistics
# ---------------------------------------------------------------------------
from src.eda import descriptive_statistics, missing_value_summary, duplicate_summary, summary_table

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)
stats = descriptive_statistics(df)
print(stats.to_string())

print("\n" + "=" * 70)
print("MISSING VALUE SUMMARY")
print("=" * 70)
missing = missing_value_summary(df)
print(missing.to_string(index=False))

print("\n" + "=" * 70)
print("DUPLICATE SUMMARY")
print("=" * 70)
dups = duplicate_summary(df)
print(f"  Total rows:           {dups['total_rows']}")
print(f"  Duplicate rows:       {dups['duplicate_count']}")
print(f"  Duplicate percentage: {dups['duplicate_percentage']}%")
print(f"  Unique rows:          {dups['unique_rows']}")

print("\n" + "=" * 70)
print("SUMMARY TABLE: Strength by Mix")
print("=" * 70)
tbl = summary_table(df, group_by="Mix", value_col="Strength")
print(tbl.to_string())

print("\n" + "=" * 70)
print("SUMMARY TABLE: Strength by Age")
print("=" * 70)
tbl2 = summary_table(df, group_by="Age", value_col="Strength")
print(tbl2.to_string())

# ---------------------------------------------------------------------------
# 2. Distribution Plots
# ---------------------------------------------------------------------------
from src.eda import plot_histogram, plot_kde, plot_boxplot, plot_violin

print("\n" + "=" * 70)
print("GENERATING DISTRIBUTION PLOTS...")
print("=" * 70)

plot_histogram(df, "Strength", output_path=FIGURES_DIR / "histogram_strength.png")
print("  Saved: figures/histogram_strength.png")

plot_histogram(df, "Replacement_Percentage", output_path=FIGURES_DIR / "histogram_replacement.png")
print("  Saved: figures/histogram_replacement.png")

plot_kde(df, "Strength", hue="Age", output_path=FIGURES_DIR / "kde_strength_by_age.png")
print("  Saved: figures/kde_strength_by_age.png")

plot_kde(df, "Strength", hue="Mix", output_path=FIGURES_DIR / "kde_strength_by_mix.png")
print("  Saved: figures/kde_strength_by_mix.png")

plot_boxplot(df, "Strength", group_by="Age", output_path=FIGURES_DIR / "boxplot_strength_by_age.png")
print("  Saved: figures/boxplot_strength_by_age.png")

plot_boxplot(df, "Strength", group_by="Mix", output_path=FIGURES_DIR / "boxplot_strength_by_mix.png")
print("  Saved: figures/boxplot_strength_by_mix.png")

plot_violin(df, "Strength", group_by="Age", output_path=FIGURES_DIR / "violin_strength_by_age.png")
print("  Saved: figures/violin_strength_by_age.png")

plot_violin(df, "Strength", group_by="Mix", output_path=FIGURES_DIR / "violin_strength_by_mix.png")
print("  Saved: figures/violin_strength_by_mix.png")

# ---------------------------------------------------------------------------
# 3. Relationship Plots
# ---------------------------------------------------------------------------
from src.eda import plot_scatter, plot_pairplot, plot_correlation_heatmap

print("\n" + "=" * 70)
print("GENERATING RELATIONSHIP PLOTS...")
print("=" * 70)

plot_scatter(
    df, x="Water_Cement_Ratio", y="Strength", hue="Age",
    add_trendline=True, output_path=FIGURES_DIR / "scatter_wc_vs_strength.png",
)
print("  Saved: figures/scatter_wc_vs_strength.png")

plot_scatter(
    df, x="Replacement_Percentage", y="Strength", hue="Age",
    output_path=FIGURES_DIR / "scatter_replacement_vs_strength.png",
)
print("  Saved: figures/scatter_replacement_vs_strength.png")

plot_correlation_heatmap(df, output_path=FIGURES_DIR / "correlation_heatmap.png")
print("  Saved: figures/correlation_heatmap.png")

plot_pairplot(df, hue="Age", output_path=FIGURES_DIR / "pairplot.png")
print("  Saved: figures/pairplot.png")

# ---------------------------------------------------------------------------
# 4. Outlier Detection
# ---------------------------------------------------------------------------
from src.eda import detect_outliers_iqr, outlier_summary_table, plot_outlier_boxplot

print("\n" + "=" * 70)
print("OUTLIER DETECTION (IQR Method, factor=1.5)")
print("=" * 70)

outliers = detect_outliers_iqr(df)
otbl = outlier_summary_table(outliers)
print(otbl.to_string(index=False))

plot_outlier_boxplot(df, output_path=FIGURES_DIR / "outlier_boxplot.png")
print("\n  Saved: figures/outlier_boxplot.png")

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ALL DONE!")
print("=" * 70)
print(f"\n  Cleaned CSV:  data/processed/cleaned_concrete_data.csv")
print(f"  Figures:      figures/ ({len(list(FIGURES_DIR.glob('*.png')))} plots saved)")
print(f"\n  Open the 'figures' folder to view all plots.")

# Close all figures to free memory
import matplotlib.pyplot as plt
plt.close("all")
