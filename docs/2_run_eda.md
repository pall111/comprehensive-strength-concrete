# Step 2: Exploratory Data Analysis (`run_eda.py`)

## What it does

Generates statistics and 13 publication-quality plots to understand the data before building models.

## Why we need this

Before training any model, we need to understand:
- What does the data look like?
- Are there patterns between WFS% and strength?
- Are there outliers or unusual values?
- How are the variables related to each other?

This is a mandatory step in any ML paper. Reviewers expect to see EDA.

## What happens inside (flow)

```
Clean CSV (848 rows)
    |
    v
1. Descriptive statistics
   - Mean, std, min, max, quartiles for each variable
   - Skewness, kurtosis
    |
    v
2. Missing value check (confirms zero missing)
    |
    v
3. Duplicate check
    |
    v
4. Distribution plots
   - Histogram of strength (shows spread)
   - Histogram of WFS% (shows balance)
   - KDE plots (smooth density curves by age and mix)
   - Boxplots (median + spread by age and mix)
   - Violin plots (full shape of distribution)
    |
    v
5. Relationship plots
   - Scatter: WFS% vs Strength (KEY PLOT: shows the effect)
   - Scatter: W/C vs Strength (shows Abrams' law)
   - Correlation heatmap (which variables relate)
   - Pairplot (everything against everything)
    |
    v
6. Outlier detection (IQR method)
    |
    v
13 PNG figures saved to figures/
```

## Input

- `data/processed/cleaned_concrete_data.csv`

## Output (13 plots)

| Plot | What it shows |
|------|--------------|
| histogram_strength.png | Distribution of strength values |
| histogram_replacement.png | Distribution of WFS replacement levels |
| kde_strength_by_age.png | Density curves at 3, 7, 28 days |
| kde_strength_by_mix.png | Density curves for each mix |
| boxplot_strength_by_age.png | Strength spread at each age |
| boxplot_strength_by_mix.png | Strength spread for each mix |
| violin_strength_by_age.png | Full shape by age |
| violin_strength_by_mix.png | Full shape by mix |
| scatter_wc_vs_strength.png | W/C ratio effect on strength |
| scatter_replacement_vs_strength.png | WFS% effect on strength |
| correlation_heatmap.png | Variable correlations |
| pairplot.png | All pairs of variables |
| outlier_boxplot.png | Outlier identification |

## Command

```
python run_eda.py
```
