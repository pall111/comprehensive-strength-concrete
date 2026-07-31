# Step 3: Model Training (`run_models.py`)

## What it does

Trains 7 different machine learning models to predict compressive strength from mix parameters, tunes their hyperparameters, and picks the best one.

## Why we need this

We want to find the best model that can predict concrete strength given:
- WFS replacement %
- Water-cement ratio
- Curing age

We train multiple models because different algorithms work differently on different data. We compare them fairly and pick the winner.

## What happens inside (flow)

```
Clean CSV (848 rows, 5 columns)
    |
    v
1. Feature Engineering (3 raw features --> 10 features)
   - Raw: Replacement%, W/C, Age
   - Added: WC*Age, Replacement*Age, Replacement*WC,
            Age^2, Replacement^2, Sand%, Log(Age)
    |
    v
2. Train/Test Split
   - 80% training (678 samples) - model learns from this
   - 20% testing (170 samples) - model is evaluated on this (never seen)
    |
    v
3. For each of 7 models:
   a. Build preprocessing pipeline (StandardScaler)
   b. Try 30 random hyperparameter combinations
   c. Use 3-fold cross-validation for each combination
   d. Pick the best combination
   e. Train final model with best params
   f. Evaluate on test set
    |
    v
4. Compare all models, rank by R2
    |
    v
5. Save all models to disk
    |
    v
Best model selected (XGBoost, R2=0.55)
```

## Models trained

| Model | Type | Simple explanation |
|-------|------|-------------------|
| Linear Regression | Baseline | Draws a straight line through the data |
| Ridge | Regularized | Like linear but prevents overfitting |
| Random Forest | Ensemble | 500 decision trees vote together |
| Gradient Boosting | Boosting | Trees that fix each other's mistakes |
| XGBoost | Boosting | Optimized version (industry standard) |
| CatBoost | Boosting | From Yandex, handles categories well |
| LightGBM | Boosting | From Microsoft, very fast |

## Why feature engineering?

With only 3 raw features, the model can't capture complex patterns. Adding interaction terms (like WFS% * Age) helps the model understand that:
- WFS concrete behaves differently at different ages
- The W/C effect depends on the age
- There are diminishing returns of WFS replacement

## Input

- `data/processed/cleaned_concrete_data.csv`

## Output

- `models/` folder with 7 saved model files (.joblib)
- `models/best_model.joblib` (the winner)
- `results/model_comparison.csv`

## Command

```
python run_models.py
```

Takes about 3 minutes.
