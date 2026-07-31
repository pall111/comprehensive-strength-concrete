# Step 7: Advanced Analysis (`run_analysis.py`)

## What it does

Generates the publication-essential plots that every ML paper must have: Actual vs Predicted, Residual Analysis, Training vs Testing comparison, and Model Stacking.

## Why we need this

Reviewers will reject a paper without these plots:
- **Actual vs Predicted:** Proves the model actually works (visual proof)
- **Residuals:** Proves errors are random, not systematic (no bias)
- **Train vs Test:** Proves the model isn't just memorizing (no overfitting)
- **Stacking:** Shows you tried combining models (advanced method)

## What happens inside (flow)

```
All 7 saved models + Test data
    |
    v
1. ACTUAL VS PREDICTED (Scatter Plot)
   - X-axis = real lab strength
   - Y-axis = model's predicted strength
   - If perfect: all points fall on the diagonal line
   - Also shows +/-2 MPa band
   - Generated for best model AND all 7 models
    |
    v
2. RESIDUAL ANALYSIS (4-panel plot)
   a. Residuals vs Predicted
      - Should look like random cloud around zero
      - If it has a pattern = model is biased
   b. Residual Histogram
      - Should look like a bell curve (normal distribution)
   c. Q-Q Plot
      - Points should follow the diagonal line
      - If they deviate = residuals aren't normal
   d. Residuals vs Actual
      - Should be random (no pattern)
    |
    v
3. TRAINING VS TESTING COMPARISON
   - Compute R2 on training data AND test data
   - If Train R2 >> Test R2 = OVERFITTING (bad)
   - If Train R2 ~ Test R2 = GOOD (model generalizes)
   - Bar chart showing both side by side
    |
    v
4. MODEL STACKING (Ensemble)
   - Take top 3 models (XGBoost, GradientBoosting, RandomForest)
   - Method 1: Simple average of their predictions
   - Method 2: Weighted average (better models get more weight)
   - Method 3: Stacking (use predictions as input to a new model)
   - Compare: Does combining models beat the single best?
    |
    v
5 plots + 2 result tables saved
```

## What to look for in the plots

**Actual vs Predicted:**
- Points close to the red diagonal = good predictions
- Points far from the line = errors
- Most points should be inside the green band

**Residual plot:**
- Should be a random cloud, NOT a funnel or curve
- Mean should be near zero (no systematic bias)

**Train vs Test bars:**
- Bars should be similar height
- If training bar is much taller = overfitting

**Stacking:**
- If ensemble R2 > single best R2, stacking helps
- Even small improvement shows you tried advanced methods

## Input

- All models in `models/` folder
- `data/processed/cleaned_concrete_data.csv`

## Output

**Plots:**
- `figures/actual_vs_predicted_best.png` — Best model scatter
- `figures/actual_vs_predicted_all.png` — All 7 models comparison
- `figures/residual_analysis.png` — 4-panel residual analysis
- `figures/train_vs_test_r2.png` — Overfitting check bar chart
- `figures/actual_vs_predicted_stacked.png` — Ensemble result

**Tables:**
- `results/train_vs_test.csv`
- `results/ensemble_comparison.csv`

## Command

```
python run_analysis.py
```

Takes about 10 seconds.
