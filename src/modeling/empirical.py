"""
Classical / empirical strength models for benchmarking against ML.

Reviewers of concrete-strength ML papers consistently ask: "Does the
machine learning model actually outperform a simple classical formula?"
This module implements the two most widely cited empirical relationships
so the ML results can be directly and fairly compared against them.

1. Abrams' Law (1918): Strength is an exponential function of the
   water-cement ratio alone:
        f_c = A / B^(w/c)
   Coefficients A and B are fit to this dataset via log-linear
   regression, exactly as done in most concrete-strength ML papers that
   use Abrams' Law as a baseline.

2. A simplified ACI-318-style age-strength gain model, which extends
   Abrams' Law with the standard logarithmic strength-gain-with-age
   relationship used in ACI 209/318 committee reports:
        f_c(t) = f_c,28 * (t / (a + b*t))
   where f_c,28 comes from the fitted Abrams' Law at 28 days and a, b
   are empirical age-development constants (typical literature defaults
   for OPC concrete are used, matching ACI 209R-92 Type I cement values).
"""

import logging
from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ACI 209R-92 age-development constants (Type I OPC, moist cured) --
# standard literature defaults used when insufficient data exists to fit
# them directly.
# ---------------------------------------------------------------------------
ACI_A_DEFAULT: float = 4.0
ACI_B_DEFAULT: float = 0.85


def fit_abrams_law(
    wc_ratio: Union[np.ndarray, pd.Series],
    strength: Union[np.ndarray, pd.Series],
) -> Dict[str, float]:
    """Fit Abrams' Law coefficients (A, B) to observed data.

    Abrams' Law: f_c = A * B^(-w/c)

    Fitting is done via log-linearization: ln(f_c) = ln(A) - (w/c)*ln(B),
    which is a standard linear regression on transformed variables.

    Parameters
    ----------
    wc_ratio : array-like
        Water-cement ratio values.
    strength : array-like
        Corresponding measured compressive strength (MPa).

    Returns
    -------
    dict
        Keys: A, B, r_squared (goodness of fit of the log-linear model).
    """
    wc = np.asarray(wc_ratio, dtype=float)
    fc = np.asarray(strength, dtype=float)

    mask = fc > 0
    wc, fc = wc[mask], fc[mask]

    log_fc = np.log(fc)

    # Linear regression: log_fc = ln(A) - ln(B) * wc
    coeffs = np.polyfit(wc, log_fc, 1)
    slope, intercept = coeffs[0], coeffs[1]

    A = float(np.exp(intercept))
    B = float(np.exp(-slope))

    # Goodness of fit
    log_fc_pred = intercept + slope * wc
    ss_res = np.sum((log_fc - log_fc_pred) ** 2)
    ss_tot = np.sum((log_fc - log_fc.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    result = {"A": round(A, 4), "B": round(B, 4), "r_squared": round(float(r_squared), 4)}
    logger.info(
        "Abrams' Law fitted: f_c = %.3f * %.3f^(-w/c), log-linear R2 = %.4f",
        A, B, r_squared,
    )
    return result


def abrams_law_predict(
    wc_ratio: Union[np.ndarray, pd.Series],
    A: float,
    B: float,
) -> np.ndarray:
    """Predict compressive strength using fitted Abrams' Law.

    Parameters
    ----------
    wc_ratio : array-like
        Water-cement ratio values.
    A, B : float
        Fitted Abrams' Law coefficients from :func:`fit_abrams_law`.

    Returns
    -------
    np.ndarray
        Predicted compressive strength (MPa). Note: this baseline uses
        W/C only and does NOT account for age or WFS replacement, by
        design -- it represents the classical single-variable model.
    """
    wc = np.asarray(wc_ratio, dtype=float)
    return A * np.power(B, -wc)


def aci_predict(
    wc_ratio: Union[np.ndarray, pd.Series],
    age_days: Union[np.ndarray, pd.Series],
    A: float,
    B: float,
    a: float = ACI_A_DEFAULT,
    b: float = ACI_B_DEFAULT,
) -> np.ndarray:
    """Predict strength using Abrams' Law (28-day) scaled by ACI age function.

    Combines the fitted Abrams' Law 28-day strength with the standard
    ACI 209R-92 age-development ratio to produce an empirical strength
    prediction that accounts for both W/C ratio and curing age --
    the fairest classical baseline against the ML models (which also
    use W/C, Age, and WFS%).

    Parameters
    ----------
    wc_ratio : array-like
        Water-cement ratio values.
    age_days : array-like
        Curing age in days.
    A, B : float
        Fitted Abrams' Law coefficients (28-day basis).
    a, b : float
        ACI 209R-92 age-development constants (defaults: Type I OPC,
        moist-cured).

    Returns
    -------
    np.ndarray
        Predicted compressive strength (MPa) at the given age.
    """
    wc = np.asarray(wc_ratio, dtype=float)
    t = np.asarray(age_days, dtype=float)

    f_c28 = abrams_law_predict(wc, A, B)
    age_ratio = t / (a + b * t)
    # Normalize so that age_ratio == 1 at t=28 (standard ACI convention)
    age_ratio_28 = 28.0 / (a + b * 28.0)
    f_c_t = f_c28 * (age_ratio / age_ratio_28)

    return f_c_t


def benchmark_against_ml(
    df: pd.DataFrame,
    ml_predictions: np.ndarray,
    wc_col: str = "Water_Cement_Ratio",
    age_col: str = "Age",
    strength_col: str = "Strength",
) -> pd.DataFrame:
    """Compare ML model predictions against classical empirical models.

    Fits Abrams' Law and the ACI age-extended version on the SAME data
    the ML model was evaluated on, then reports R2/RMSE/MAE for all
    three approaches side by side.

    Parameters
    ----------
    df : pd.DataFrame
        Test data containing wc_col, age_col, strength_col.
    ml_predictions : array-like
        ML model's predicted strength values for the same rows in df.
    wc_col, age_col, strength_col : str
        Column names.

    Returns
    -------
    pd.DataFrame
        Comparison table: Method, R2, RMSE, MAE, MAPE.
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    y_true = df[strength_col].values
    wc = df[wc_col].values
    age = df[age_col].values

    # Fit Abrams' Law on this data
    abrams_params = fit_abrams_law(wc, y_true)
    abrams_pred = abrams_law_predict(wc, abrams_params["A"], abrams_params["B"])

    # ACI age-extended model
    aci_pred = aci_predict(wc, age, abrams_params["A"], abrams_params["B"])

    def _metrics(y_pred: np.ndarray) -> Tuple[float, float, float, float]:
        r2 = r2_score(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
        return r2, rmse, mae, mape

    rows = []
    for name, pred in [
        ("Abrams' Law (W/C only)", abrams_pred),
        ("ACI 209 age-extended (W/C + Age)", aci_pred),
        ("ML Model (W/C + Age + WFS% + engineered)", np.asarray(ml_predictions)),
    ]:
        r2, rmse, mae, mape = _metrics(pred)
        rows.append({
            "Method": name,
            "R2": round(r2, 4),
            "RMSE": round(rmse, 3),
            "MAE": round(mae, 3),
            "MAPE_pct": round(mape, 2),
        })

    result = pd.DataFrame(rows)
    logger.info("Classical vs ML benchmark:\n%s", result.to_string(index=False))
    return result
