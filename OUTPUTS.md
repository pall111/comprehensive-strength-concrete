# Output Documentation

## Project: Explainable ML Framework for Fly Ash Concrete Mix Design

This document describes every output produced by the preprocessing and EDA pipeline.

---

## How to Run

```bash
# From the project root: c:\Users\Mahe\Desktop\concrete

# Run preprocessing only
python run_pipeline.py

# Run preprocessing + full EDA (stats + all plots)
python run_eda.py
```

---

## Directory Structure After Running

```
concrete/
├── data/
│   ├── raw/
│   │   └── work_statistical_sampling_356_joint.xlsx   (original dataset)
│   └── processed/
│       └── cleaned_concrete_data.csv                  (cleaned output)
├── figures/                                           (all EDA plots)
│   ├── histogram_strength.png
│   ├── histogram_replacement.png
│   ├── kde_strength_by_age.png
│   ├── kde_strength_by_mix.png
│   ├── boxplot_strength_by_age.png
│   ├── boxplot_strength_by_mix.png
│   ├── violin_strength_by_age.png
│   ├── violin_strength_by_mix.png
│   ├── scatter_wc_vs_strength.png
│   ├── scatter_replacement_vs_strength.png
│   ├── correlation_heatmap.png
│   ├── pairplot.png
│   └── outlier_boxplot.png
├── src/
│   ├── preprocessing/    (data loading & cleaning modules)
│   └── eda/              (visualization & statistics modules)
├── run_pipeline.py       (preprocessing entry point)
└── run_eda.py            (full EDA entry point)
```

---

## 1. Cleaned Dataset

**File:** `data/processed/cleaned_concrete_data.csv`

### Columns

| Column | Type | Description |
|--------|------|-------------|
| Mix | string | Mix designation (e.g., CM, O100S90FS10, O100S85FS17.5) |
| Replacement_Percentage | float | Fly ash replacement level (0.0 = control, 10.0 = 10%, etc.) |
| Water_Cement_Ratio | float | Water-to-cement ratio (0.35, 0.40, 0.45) |
| Age | integer | Curing age in days (3, 7, or 28) |
| Strength | float | Compressive strength in MPa |

### What the Preprocessing Did

1. **Loaded** the Excel file, auto-detecting merged/multi-row headers.
2. **Extracted** the replacement percentage from mix names (e.g., `O100S90FS10` maps to 10%).
3. **Melted** wide-format strength columns (3-day, 7-day, 28-day) into tidy long format.
4. **Cleaned** empty rows/columns, stripped whitespace.
5. **Validated** data types and coerced where needed.
6. **Removed** 46 exact duplicate rows.
7. **Confirmed** zero missing values in the final dataset.

### Final Dataset Stats

- **Rows:** 848
- **Columns:** 5
- **Duplicates remaining:** 0
- **Missing values:** 0

---

## 2. Console Outputs (printed when you run `run_eda.py`)

### Descriptive Statistics

Printed table with these metrics for each numeric column:

| Metric | Meaning |
|--------|---------|
| count | Number of non-null values |
| mean | Arithmetic mean |
| std | Standard deviation |
| min | Minimum value |
| 25% | First quartile (Q1) |
| 50% | Median (Q2) |
| 75% | Third quartile (Q3) |
| max | Maximum value |
| skewness | Asymmetry of distribution (0 = symmetric, positive = right-tailed) |
| kurtosis | Tail heaviness relative to normal distribution |
| cv | Coefficient of variation (%) — relative variability |
| iqr | Interquartile range (Q3 - Q1) |
| missing | Count of NaN values |
| missing_pct | Percentage of missing values |

### Missing Value Summary

A table showing each column, its missing count, missing percentage, and data type. Confirms data completeness.

### Duplicate Summary

Reports:
- Total rows in the dataset
- Number of duplicate rows found
- Percentage of duplicates
- Number of unique rows

### Summary Tables

Two grouped tables:
- **Strength by Mix:** Shows count, mean, std, min, median, max of compressive strength for each mix designation.
- **Strength by Age:** Same metrics grouped by curing age (3, 7, 28 days).

### Outlier Detection Report

IQR-based outlier analysis for each numeric column showing:
- Q1, Q3, IQR values
- Lower and upper bounds (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
- Count and percentage of outliers

---

## 3. Figures (Saved Plots)

All figures are saved at **300 DPI** with publication-quality formatting (serif fonts, clean axes, no top/right spines, subtle gridlines).

---

### 3.1 histogram_strength.png

**Type:** Histogram

**Shows:** Distribution of compressive strength values across all samples.

**Key features:**
- Bars represent frequency of strength values in each bin
- Dashed line marks the mean
- Dash-dot line marks the median
- Helps identify whether strength is normally distributed, skewed, or multimodal

**Interpretation:** If the mean and median are close together, the distribution is roughly symmetric. Gaps or multiple peaks suggest distinct sub-populations (e.g., different ages or replacement levels).

---

### 3.2 histogram_replacement.png

**Type:** Histogram

**Shows:** Distribution of fly ash replacement percentages in the dataset.

**Interpretation:** Shows how balanced the dataset is across replacement levels. Uneven distribution may indicate sampling bias that should be acknowledged in the study.

---

### 3.3 kde_strength_by_age.png

**Type:** Kernel Density Estimation (KDE) plot

**Shows:** Smoothed probability density of strength, with separate curves for each curing age (3, 7, 28 days).

**Interpretation:**
- Curves shifting right with age = strength gain over time (expected)
- Overlap between curves = variability within each age group
- Width of each curve = spread of values at that age

---

### 3.4 kde_strength_by_mix.png

**Type:** KDE plot

**Shows:** Density curves of strength separated by mix type.

**Interpretation:** Allows visual comparison of how each fly ash replacement level affects the strength distribution. Control mix (CM) should typically show the highest peak position.

---

### 3.5 boxplot_strength_by_age.png

**Type:** Boxplot

**Shows:** Five-number summary (min, Q1, median, Q3, max) of strength for each curing age.

**Key features:**
- Box spans IQR (middle 50% of data)
- Line inside box = median
- Whiskers extend to 1.5x IQR
- Dots beyond whiskers = outliers

**Interpretation:** Median strength should increase from 3 to 7 to 28 days. Larger boxes indicate more variability.

---

### 3.6 boxplot_strength_by_mix.png

**Type:** Boxplot

**Shows:** Strength distribution for each mix designation.

**Interpretation:** Compare median positions and spread across mixes. Control mix (CM) vs fly ash mixes reveals how replacement level affects strength consistency.

---

### 3.7 violin_strength_by_age.png

**Type:** Violin plot

**Shows:** Full probability density shape of strength at each age, with quartile lines inside.

**Interpretation:** Combines boxplot information with density shape. Wider sections indicate more data concentration. Bimodal shapes within one age group may suggest sub-populations.

---

### 3.8 violin_strength_by_mix.png

**Type:** Violin plot

**Shows:** Density shape of strength for each mix type.

**Interpretation:** Reveals whether each mix has a unimodal or multimodal distribution, and how tight or spread the strength values are.

---

### 3.9 scatter_wc_vs_strength.png

**Type:** Scatter plot with trendline

**Shows:** Relationship between water-cement ratio (x-axis) and compressive strength (y-axis), color-coded by age.

**Key features:**
- Each point = one observation
- Color = curing age
- Dashed line = linear trend with slope displayed

**Interpretation:** Higher W/C ratio typically reduces strength. The trendline slope quantifies this relationship. Color separation shows the age effect.

---

### 3.10 scatter_replacement_vs_strength.png

**Type:** Scatter plot

**Shows:** Fly ash replacement percentage vs compressive strength, color-coded by age.

**Interpretation:** The key research question — how does replacement level affect strength? Look for an optimal range where strength is maximized or remains acceptable.

---

### 3.11 correlation_heatmap.png

**Type:** Correlation matrix heatmap (Pearson)

**Shows:** Pairwise linear correlations between all numeric variables.

**Key features:**
- Values range from -1 (perfect negative) to +1 (perfect positive)
- Color intensity indicates strength of correlation
- Lower triangle only (upper is redundant)
- Annotated with exact correlation coefficients

**Interpretation:**
- Strong negative correlation between W/C ratio and strength = expected
- Positive correlation between age and strength = expected
- The correlation between replacement percentage and strength reveals the fly ash effect

---

### 3.12 pairplot.png

**Type:** Pair plot (scatterplot matrix)

**Shows:** Every numeric variable plotted against every other, with KDE on the diagonal.

**Key features:**
- Diagonal = density plot of each variable
- Off-diagonal = bivariate scatter plots
- Color = curing age

**Interpretation:** Quick visual scan of all pairwise relationships simultaneously. Useful for spotting non-linear patterns, clusters, or interactions that a single correlation number might miss.

---

### 3.13 outlier_boxplot.png

**Type:** Multi-column boxplot for outlier visualization

**Shows:** Boxplots of all numeric columns side by side, with outlier points highlighted in red.

**Interpretation:** Quickly identifies which variables have outliers and how extreme they are. Important for deciding whether to remove, cap, or retain outliers before modelling.

---

## 4. How to Use Outputs in Your Research Paper

| Section | Relevant Output |
|---------|-----------------|
| Data Description | Descriptive statistics, missing value summary |
| Methodology - Data Preprocessing | Preprocessing summary (console), cleaned CSV |
| Results - Strength Development | KDE by age, boxplot by age, scatter (age vs strength) |
| Results - Effect of Fly Ash | Scatter (replacement vs strength), boxplot by mix |
| Results - W/C Ratio Effect | Scatter (W/C vs strength), correlation heatmap |
| Results - Data Quality | Outlier boxplot, duplicate summary |
| Multivariate Analysis | Pairplot, correlation heatmap |

---

## 5. Reusing with a Different Dataset

All modules are dataset-agnostic. To use with new data:

```python
import pandas as pd
from src.eda import plot_histogram, descriptive_statistics, detect_outliers_iqr

# Load any DataFrame
df = pd.read_csv("path/to/your/data.csv")

# Get stats
stats = descriptive_statistics(df)

# Plot any numeric column
fig = plot_histogram(df, "your_column", output_path="figures/your_plot.png")

# Detect outliers
outliers = detect_outliers_iqr(df, columns=["col1", "col2"], factor=1.5)
```

No hardcoded paths. Pass your data and output locations as arguments.
