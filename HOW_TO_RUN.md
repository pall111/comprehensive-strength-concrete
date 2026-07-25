# How to Run

Open terminal, navigate to project folder:

```
cd C:\Users\Mahe\Desktop\concrete
```

Install dependencies (one time):

```
pip install -r requirements.txt
pip install shap
```

---

## Run Everything (in order)

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `python run_pipeline.py` | Clean raw data → CSV |
| 2 | `python run_eda.py` | Stats + 13 plots |
| 3 | `python run_models.py` | Train 5 models, pick best |
| 4 | `python run_explainability.py` | SHAP + PDP + ICE plots |
| 5 | `python inverse_design.py` | Recommend optimal mix (interactive) |

Run them in order. Each step takes a few seconds except Step 3 (5-15 min).

---

## What Each Step Outputs

**Step 1** → `data/processed/cleaned_concrete_data.csv`

**Step 2** → `figures/` (histograms, boxplots, violin, scatter, heatmap, pairplot, outliers)

**Step 3** → `models/best_model.joblib` + `results/model_comparison.csv`

**Step 4** → `figures/` (shap_summary, shap_bar, shap_beeswarm, shap_dependence, pdp_grid, ice plots, perm_importance)

**Step 5** → `outputs/recommendations/` (CSV, Excel, JSON, PDF + SHAP waterfall and force plots)

---

## Troubleshooting

- **"Model not found"** → Run Step 3 first
- **Missing package** → `pip install -r requirements.txt && pip install shap`
- **Step 3 is slow** → Normal. Hyperparameter tuning takes time.
