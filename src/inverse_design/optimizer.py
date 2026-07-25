"""
Prediction engine for candidate concrete mixes.

Loads the trained ML model and predicts compressive strength for
all generated candidate mixes.
"""

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.inverse_design.constraints import DesignConstraints

logger = logging.getLogger(__name__)

# Default model path
DEFAULT_MODEL_PATH: str = "models/best_model.joblib"


def load_trained_model(
    model_path: Optional[str] = None,
) -> Any:
    """Load the trained model from disk.

    Parameters
    ----------
    model_path : str, optional
        Path to the saved model. Defaults to DEFAULT_MODEL_PATH.

    Returns
    -------
    object
        Loaded sklearn Pipeline or estimator.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    """
    import joblib

    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {path.resolve()}\n"
            "Run the ML pipeline first to train and save models."
        )

    model = joblib.load(path)
    logger.info("Model loaded from: %s", path)
    return model


def predict_candidates(
    model: Any,
    candidates: pd.DataFrame,
    constraints: DesignConstraints,
) -> pd.DataFrame:
    """Predict compressive strength for all candidate mixes.

    Parameters
    ----------
    model : estimator
        Loaded trained model (Pipeline).
    candidates : pd.DataFrame
        Candidate mixes with columns:
        Replacement_Percentage, Water_Cement_Ratio, Age.
    constraints : DesignConstraints
        User constraints (used for computing prediction error).

    Returns
    -------
    pd.DataFrame
        Candidates augmented with:
        - Predicted_Strength: predicted compressive strength (MPa)
        - Prediction_Error: |predicted - target| (MPa)
    """
    feature_cols = ["Replacement_Percentage", "Water_Cement_Ratio", "Age"]

    X = candidates[feature_cols].copy()
    predictions = model.predict(X)

    result = candidates.copy()
    result["Predicted_Strength"] = np.round(predictions, 4)
    result["Prediction_Error"] = np.round(
        np.abs(predictions - constraints.target_strength), 4
    )

    logger.info(
        "Predictions complete: %d candidates. "
        "Strength range: [%.2f, %.2f] MPa.",
        len(result),
        result["Predicted_Strength"].min(),
        result["Predicted_Strength"].max(),
    )
    return result
