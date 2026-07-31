# Step 6: Proving 10% is Optimal (`run_optimal_mix.py`)

## What it does

Generates 5 pieces of evidence that 10% WFS replacement is the optimal mix design.

## Why we need this

The main conclusion of the paper is: "10% Waste Foundry Sand replacement is optimal." We need to PROVE this using multiple methods, not just say it. This script builds the evidence.

## What happens inside (flow)

```
Clean data + Best model
    |
    v
EVIDENCE 1: Experimental Data
    - Group actual lab data by WFS%
    - Calculate mean strength at each level
    - Find which level has highest mean
    |
    v
EVIDENCE 2: Model Prediction Curve
    - Generate mixes from 0% to 30% in tiny 0.5% steps
    - Predict strength for ALL of them
    - Plot continuous curve
    - Find the peak (where curve is highest)
    |
    v
EVIDENCE 3: SHAP Contribution
    - Look at SHAP value for WFS% feature at each level
    - SHAP > 0 means "WFS helps strength"
    - SHAP < 0 means "WFS hurts strength"
    - Find where it crosses zero (the tipping point)
    |
    v
EVIDENCE 4: Performance Index
    - Combine strength (70% weight) + sustainability (30% weight)
    - Higher WFS% = more sustainable (waste reuse)
    - But too much WFS = lower strength
    - Find the sweet spot that maximizes BOTH
    |
    v
EVIDENCE 5: Statistical Tests
    - t-test: Is 10% WFS significantly different from 0%? 15%? 20%?
    - If p < 0.05, the difference is statistically significant
    - Proves it's not random chance
    |
    v
Conclusion: Multiple evidence points converge on ~10%
```

## What each evidence proves

| Evidence | What it proves |
|----------|---------------|
| 1. Experimental data | Lab results show peak strength near 10% |
| 2. Model curve | AI prediction shows smooth peak around 10% |
| 3. SHAP analysis | WFS contribution is positive up to ~10%, then turns negative |
| 4. Performance index | Best balance of strength + sustainability at ~10% |
| 5. Statistical tests | 10% is significantly better than higher levels (p < 0.05) |

## Input

- `models/best_model.joblib`
- `data/processed/cleaned_concrete_data.csv`

## Output

**Plots:**
- `figures/optimal_wfs_curve_28day.png` — Prediction curve at 28 days
- `figures/optimal_wfs_curve_all_ages.png` — Curves at 3, 7, 28 days
- `figures/shap_wfs_contribution_bar.png` — SHAP positive/negative bars
- `figures/performance_index_vs_wfs.png` — Dual-axis strength + index

**Tables:**
- `results/strength_by_replacement.csv`
- `results/optimal_wfs_by_condition.csv`
- `results/shap_by_wfs_level.csv`
- `results/statistical_tests_10pct.csv`

## Command

```
python run_optimal_mix.py
```

Takes about 10 seconds.
