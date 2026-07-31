"""
Uncertainty quantification via bootstrap prediction intervals.

Provides confidence bounds around point predictions by resampling the
training data and refitting the model many times, giving engineers a
realistic range (e.g., "35 +/- 4 MPa") instead of a single number.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone

logger = logging.getLogger(__name__)


def bootstrap_prediction_interval(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_query: pd.DataFrame,
    n_bootstrap: int = 200,
    confidence: float = 0.90,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute bootstrap-based prediction intervals for query points.

    Refits the model on `n_bootstrap` resampled versions of the training
    data and collects the distribution of predictions for each query
    point, then reports the mean and percentile-based interval.

    Parameters
    ----------
    model : estimator
        An unfitted or fitted sklearn-compatible estimator/Pipeline.
        A fresh clone is refit on each bootstrap sample.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    X_query : pd.DataFrame
        Points to predict with uncertainty bounds.
    n_bootstrap : int
        Number of bootstrap resamples (default 200).
    confidence : float
        Confidence level for the interval (default 0.90 = 90%).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        One row per query point with columns:
        Mean_Prediction, Lower_Bound, Upper_Bound, Std_Dev, Interval_Width.
    """
    rng = np.random.RandomState(random_state)
    n_train = len(X_train)
    n_query = len(X_query)

    predictions = np.zeros((n_bootstrap, n_query))

    alpha = 1.0 - confidence
    lower_pct = (alpha / 2) * 100
    upper_pct = (1 - alpha / 2) * 100

    logger.info(
        "Running %d bootstrap resamples for prediction intervals (%.0f%% CI)...",
        n_bootstrap, confidence * 100,
    )

    for b in range(n_bootstrap):
        idx = rng.randint(0, n_train, size=n_train)
        X_resampled = X_train.iloc[idx]
        y_resampled = y_train.iloc[idx]

        model_clone = clone(model)
        model_clone.fit(X_resampled, y_resampled)
        predictions[b, :] = model_clone.predict(X_query)

    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)
    lower_bound = np.percentile(predictions, lower_pct, axis=0)
    upper_bound = np.percentile(predictions, upper_pct, axis=0)

    result = pd.DataFrame({
        "Mean_Prediction": np.round(mean_pred, 3),
        "Lower_Bound": np.round(lower_bound, 3),
        "Upper_Bound": np.round(upper_bound, 3),
        "Std_Dev": np.round(std_pred, 3),
        "Interval_Width": np.round(upper_bound - lower_bound, 3),
    })

    logger.info(
        "Bootstrap complete. Mean interval width: %.2f MPa (%.0f%% CI).",
        result["Interval_Width"].mean(), confidence * 100,
    )
    return result


def plot_prediction_interval_curve(
    x_values: np.ndarray,
    interval_df: pd.DataFrame,
    x_label: str = "Feature Value",
    y_label: str = "Predicted Strength (MPa)",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (9, 6),
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot a prediction curve with shaded confidence interval band.

    Parameters
    ----------
    x_values : array-like
        X-axis values corresponding to each row in interval_df.
    interval_df : pd.DataFrame
        Output from :func:`bootstrap_prediction_interval`.
    x_label, y_label : str
        Axis labels.
    title : str, optional
        Plot title.
    figsize : tuple
        Figure dimensions.
    output_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib Figure object.
    """
    if title is None:
        title = "Prediction with Bootstrap Confidence Interval"

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        x_values, interval_df["Mean_Prediction"],
        color="#2C3E50", linewidth=2.2, label="Mean prediction", zorder=3,
    )
    ax.fill_between(
        x_values,
        interval_df["Lower_Bound"],
        interval_df["Upper_Bound"],
        color="#3498DB", alpha=0.25, label="90% confidence interval", zorder=2,
    )

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Prediction interval plot saved: %s", output_path)

    return fig
