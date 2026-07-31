# Step 8: Inverse Design Engine (`inverse_design.py`)

## What it does

An interactive AI tool that works BACKWARDS: instead of predicting strength from a mix, it recommends the BEST mix for a target strength.

## Why we need this

Traditional approach: "I have this mix, what strength will I get?"
Our approach: "I NEED this strength, what mix should I use?"

This is the practical application — an engineer can use this tool to design concrete without trial-and-error experiments.

## What happens inside (flow)

```
User runs: python inverse_design.py
    |
    v
1. ASK USER FOR INPUTS:
   - Desired strength (e.g., 35 MPa)
   - Curing age (3, 7, or 28 days)
   - Maximum WFS% allowed (e.g., 20%)
   - W/C ratio (exact value or auto-search)
   - Acceptable error (default +/-0.5 MPa)
   - How many recommendations (default 5)
    |
    v
2. GENERATE CANDIDATES:
   - Create 3,000+ possible mixes
   - WFS from 0% to max in 0.1% steps
   - W/C from 0.35 to 0.45 in 0.01 steps
    |
    v
3. PREDICT STRENGTH:
   - Load the best trained model
   - Predict strength for ALL 3,000+ candidates
    |
    v
4. RANK CANDIDATES:
   - Score each mix on 3 criteria:
     * 50% weight: How close to target strength?
     * 30% weight: Higher WFS% = more sustainable
     * 20% weight: Lower W/C = better durability
   - Sort by total score
    |
    v
5. DISPLAY TOP 5 RECOMMENDATIONS:
   - Formatted table with rank, WFS%, W/C, strength, error, score
   - Highlight the best one
    |
    v
6. EXPLAIN BEST RECOMMENDATION (SHAP):
   - Compute SHAP values for the #1 recommendation
   - Show contribution of each feature
   - Generate waterfall plot and force plot
   - Write engineering explanation in plain language
    |
    v
7. EXPORT REPORTS:
   - CSV (for data analysis)
   - Excel (for sharing with team)
   - JSON (for software integration)
   - PDF (for printing/submission)
    |
    v
Everything saved to outputs/recommendations/
```

## Example interaction

```
Desired Compressive Strength (MPa): 35
Desired Curing Age (days): 28
Maximum WFS Replacement %: 20
Water Cement Ratio: B (auto-search)
Max error: [Enter for 0.5]
Top K: [Enter for 5]
```

The system then shows:
```
Rank  WFS%   W/C     Strength    Error      Score
1     10.2%  0.350   35.12 MPa   +/-0.12    0.9234
2     9.8%   0.350   34.85 MPa   +/-0.15    0.9156
3     11.0%  0.350   35.31 MPa   +/-0.31    0.8987
...
```

## Input

- `models/best_model.joblib`
- User inputs (interactive)

## Output

- Terminal: recommendation table + SHAP explanation
- `outputs/recommendations/shap/waterfall_plot.png`
- `outputs/recommendations/shap/force_plot.png`
- `outputs/recommendations/recommendations_*.csv`
- `outputs/recommendations/recommendations_*.xlsx`
- `outputs/recommendations/recommendations_*.json`
- `outputs/recommendations/recommendations_*.pdf`

## Command

```
python inverse_design.py
```

Interactive (asks questions, then gives answers).
