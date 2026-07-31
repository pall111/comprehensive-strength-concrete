# Step 5: Explainability (`run_explainability.py`)

## What it does

Explains HOW and WHY the best model makes its predictions using SHAP values, Partial Dependence Plots, and ICE curves.

## Why we need this

A model that just says "predicted strength = 35 MPa" isn't useful for a research paper. We need to answer:
- Which feature matters most? (Age? W/C? WFS%?)
- In what direction? (Does more WFS increase or decrease strength?)
- Is the relationship linear or non-linear?
- Does the effect change depending on other features?

This is the "Explainable AI" part of the paper title.

## What happens inside (flow)

```
Best model (XGBoost) + Test data
    |
    v
1. Compute SHAP values for all 170 test samples
   (SHAP = how much each feature pushed the prediction up or down)
    |
    v
2. SHAP Summary Plot
   - Shows all features ranked by importance
   - Color shows if high/low value helps or hurts
    |
    v
3. SHAP Bar Plot
   - Simple bar chart of mean |SHAP| per feature
    |
    v
4. SHAP Beeswarm Plot
   - Each dot = one sample
   - Position = SHAP value (left=hurts, right=helps)
    |
    v
5. SHAP Dependence Plots (1 per feature)
   - X-axis = feature value
   - Y-axis = SHAP contribution
   - Shows the exact relationship shape
    |
    v
6. Partial Dependence Plots (PDP)
   - Average model prediction when we vary one feature
   - Shows marginal effect of each feature
    |
    v
7. ICE Plots (Individual Conditional Expectation)
   - Like PDP but shows individual curves for each sample
   - Reveals heterogeneity (different samples react differently)
    |
    v
8. Permutation Importance
   - Shuffle one feature's values randomly
   - Measure how much R2 drops
   - Bigger drop = more important feature
    |
    v
Feature ranking + 12 plots saved
```

## Key concepts explained simply

**SHAP value:** "Feature X pushed this prediction UP by 3 MPa" or "DOWN by 2 MPa"

**PDP:** "On average, increasing WFS from 0% to 10% increases predicted strength by 2 MPa"

**ICE:** "For sample #1, increasing WFS helps. For sample #50, it hurts. They're different."

**Permutation Importance:** "If I randomly scramble the Age column, the model gets 43% worse. So Age is very important."

## Input

- `models/best_model.joblib`
- `data/processed/cleaned_concrete_data.csv`

## Output (12 plots)

| Plot | What it shows |
|------|--------------|
| shap_summary.png | Global feature importance + direction |
| shap_bar.png | Simple importance ranking |
| shap_beeswarm.png | Detailed SHAP distribution |
| shap_dependence_replacement_percentage.png | How WFS% affects prediction |
| shap_dependence_water_cement_ratio.png | How W/C affects prediction |
| shap_dependence_age.png | How age affects prediction |
| pdp_grid.png | Average marginal effects |
| ice_replacement_percentage.png | Individual WFS% curves |
| ice_water_cement_ratio.png | Individual W/C curves |
| ice_age.png | Individual age curves |
| perm_importance.png | Permutation-based ranking |

## Command

```
python run_explainability.py
```

Takes about 10 seconds.
