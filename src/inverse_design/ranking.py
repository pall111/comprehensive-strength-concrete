"""
Weighted scoring and ranking system for candidate mixes.

Ranks candidate mixes based on configurable weights for:
- Prediction accuracy (closeness to target strength)
- Sustainability (higher fly ash replacement = better)
- Lower water-cement ratio (lower = better)
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.inverse_design.constraints import DesignConstraints

logger = logging.getLogger(__name__)


@dataclass
class RankingWeights:
    """Configurable weights for the scoring system.

    Attributes
    ----------
    accuracy : float
        Weight for prediction accuracy (closeness to target). Default 0.5.
    sustainability : float
        Weight for sustainability (higher replacement %). Default 0.3.
    low_wc_ratio : float
        Weight for lower water-cement ratio. Default 0.2.
    """

    accuracy: float = 0.50
    sustainability: float = 0.30
    low_wc_ratio: float = 0.20

    def __post_init__(self) -> None:
        total = self.accuracy + self.sustainability + self.low_wc_ratio
        if abs(total - 1.0) > 1e-6:
            logger.warning(
                "Weights sum to %.3f (expected 1.0). Normalizing.", total
            )
            self.accuracy /= total
            self.sustainability /= total
            self.low_wc_ratio /= total


def rank_candidates(
    candidates: pd.DataFrame,
    constraints: DesignConstraints,
    weights: Optional[RankingWeights] = None,
) -> pd.DataFrame:
    """Score and rank candidate mixes.

    Parameters
    ----------
    candidates : pd.DataFrame
        Candidates with Predicted_Strength, Prediction_Error columns.
    constraints : DesignConstraints
        User constraints (for filtering by max error).
    weights : RankingWeights, optional
        Scoring weights.

    Returns
    -------
    pd.DataFrame
        Ranked candidates with Score and Confidence columns, sorted
        by Score descending. Only includes candidates within max_error.
    """
    if weights is None:
        weights = RankingWeights()

    df = candidates.copy()

    # Filter candidates within acceptable error
    df = df[df["Prediction_Error"] <= constraints.max_error].copy()

    if df.empty:
        logger.warning(
            "No candidates within ±%.2f MPa of target %.2f MPa. "
            "Expanding to top 50 closest candidates.",
            constraints.max_error,
            constraints.target_strength,
        )
        df = candidates.nsmallest(50, "Prediction_Error").copy()

    # Compute component scores (all normalized to 0-1, higher = better)
    # 1. Accuracy score: inverse of error (lower error = higher score)
    max_error = df["Prediction_Error"].max()
    if max_error > 0:
        df["Accuracy_Score"] = 1.0 - (df["Prediction_Error"] / max_error)
    else:
        df["Accuracy_Score"] = 1.0

    # 2. Sustainability score: higher replacement % = better
    max_replacement = df["Replacement_Percentage"].max()
    if max_replacement > 0:
        df["Sustainability_Score"] = (
            df["Replacement_Percentage"] / max_replacement
        )
    else:
        df["Sustainability_Score"] = 0.0

    # 3. Low W/C ratio score: lower ratio = better
    max_wc = df["Water_Cement_Ratio"].max()
    min_wc = df["Water_Cement_Ratio"].min()
    if max_wc > min_wc:
        df["WC_Score"] = 1.0 - (
            (df["Water_Cement_Ratio"] - min_wc) / (max_wc - min_wc)
        )
    else:
        df["WC_Score"] = 1.0

    # Overall weighted score
    df["Score"] = (
        weights.accuracy * df["Accuracy_Score"]
        + weights.sustainability * df["Sustainability_Score"]
        + weights.low_wc_ratio * df["WC_Score"]
    )
    df["Score"] = np.round(df["Score"], 6)

    # Confidence: based on closeness to target (exponential decay)
    df["Confidence"] = np.round(
        np.exp(-df["Prediction_Error"] / constraints.max_error) * 100, 1
    )

    # Sort by score descending
    df = df.sort_values("Score", ascending=False).reset_index(drop=True)

    # Select top K
    top_k = min(constraints.top_k, len(df))
    df = df.head(top_k).copy()
    df.insert(0, "Rank", range(1, top_k + 1))

    logger.info("Ranked %d candidates. Top score: %.4f", top_k, df["Score"].iloc[0])
    return df
