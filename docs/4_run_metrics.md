# Step 4: Detailed Metrics (`run_metrics.py`)

## What it does

Evaluates all trained models with comprehensive metrics: R2, RMSE, MAE, accuracy, precision, correlation, and bias analysis.

## Why we need this

A single metric (R2) isn't enough for a paper. Reviewers want to see:
- How accurate are predictions? (within how many MPa?)
- How precise? (within what % of actual?)
- Is there systematic bias? (does it always over/under-predict?)
- Is the correlation statistically significant?

## What happens inside (flow)

```
Saved models + Test data (170 samples)
    |
    v
For each of 7 models:
    |
    v
1. Load model, predict on test set
    |
    v
2. Compute core metrics:
   - R2: how much variance is explained
   - RMSE: average error in MPa
   - MAE: average absolute error
   - MAPE: average % error
   - Explained Variance
    |
    v
3. Compute accuracy (absolute tolerance):
   - % predictions within +/-1 MPa
   - % predictions within +/-2 MPa
   - % predictions within +/-3 MPa
   - % predictions within +/-5 MPa
    |
    v
4. Compute precision (relative tolerance):
   - % predictions within +/-5% of actual
   - % predictions within +/-10% of actual
   - % predictions within +/-15% of actual
    |
    v
5. Compute correlation:
   - Pearson r (strength of linear relationship)
   - p-value (statistical significance)
    |
    v
6. Compute bias:
   - Mean error (positive = overpredicts)
   - Max error (worst single prediction)
    |
    v
4 tables printed + CSV saved
```

## What accuracy and precision mean here

**Accuracy** = "How many predictions land within a fixed MPa band?"
- Example: Accuracy +/-2 MPa = 85.3% means 85.3% of predictions are within 2 MPa of the real value

**Precision** = "How many predictions land within a relative % band?"
- Example: Precision +/-10% = 84.7% means 84.7% of predictions are within 10% of the real value

These are the regression equivalents of classification accuracy/precision.

## Input

- Saved models in `models/` folder
- `data/processed/cleaned_concrete_data.csv`

## Output

- Console: 4 detailed tables
- `results/detailed_metrics.csv`

## Command

```
python run_metrics.py
```

Takes about 5 seconds (no training, just evaluation).
