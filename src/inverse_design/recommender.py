"""
Recommendation engine orchestrator.

Coordinates the full workflow: search → predict → rank → explain.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.inverse_design.constraints import DesignConstraints
from src.inverse_design.explainer import explain_recommendation
from src.inverse_design.optimizer import load_trained_model, predict_candidates
from src.inverse_design.ranking import RankingWeights, rank_candidates
from src.inverse_design.search import generate_candidates

logger = logging.getLogger(__name__)

# Feature columns used by the model
FEATURE_NAMES = ["Replacement_Percentage", "Water_Cement_Ratio", "Age"]


class MixRecommender:
    """AI-based inverse concrete mix design recommendation engine.

    Orchestrates the full pipeline: candidate generation, prediction,
    ranking, and explainability.

    Parameters
    ----------
    model_path : str, optional
        Path to the trained model file.
    weights : RankingWeights, optional
        Scoring weights.
    replacement_step : float
        Increment for fly ash replacement %.
    wc_step : float
        Increment for water-cement ratio.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        weights: Optional[RankingWeights] = None,
        replacement_step: float = 0.1,
        wc_step: float = 0.01,
    ) -> None:
        self.model = load_trained_model(model_path)
        self.weights = weights or RankingWeights()
        self.replacement_step = replacement_step
        self.wc_step = wc_step
        logger.info("MixRecommender initialized.")

    def recommend(
        self,
        constraints: DesignConstraints,
        explain: bool = True,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate recommendations for the given constraints.

        Parameters
        ----------
        constraints : DesignConstraints
            User-defined engineering requirements.
        explain : bool
            Whether to generate SHAP explanation for the best mix.
        output_dir : str, optional
            Directory for saving explanation outputs.

        Returns
        -------
        dict
            Keys:
            - constraints: the input constraints
            - candidates_count: total candidates evaluated
            - recommendations: pd.DataFrame of ranked mixes
            - best_mix: pd.Series of the best recommendation
            - explanation: dict (if explain=True)
        """
        if output_dir is None:
            output_dir = "outputs/recommendations/shap"

        # Step 1: Generate candidates
        logger.info("Step 1: Generating candidate mixes...")
        candidates = generate_candidates(
            constraints,
            replacement_step=self.replacement_step,
            wc_step=self.wc_step,
        )

        # Step 2: Predict strength for all candidates
        logger.info("Step 2: Predicting compressive strength...")
        candidates = predict_candidates(self.model, candidates, constraints)

        # Step 3: Rank candidates
        logger.info("Step 3: Ranking candidates...")
        recommendations = rank_candidates(
            candidates, constraints, weights=self.weights
        )

        # Step 4: Explain best recommendation
        explanation = None
        if explain and not recommendations.empty:
            logger.info("Step 4: Generating SHAP explanation...")
            best_mix = recommendations.iloc[0]
            explanation = explain_recommendation(
                model=self.model,
                recommendation=best_mix,
                feature_names=FEATURE_NAMES,
                output_dir=output_dir,
            )

        result = {
            "constraints": constraints,
            "candidates_count": len(candidates),
            "recommendations": recommendations,
            "best_mix": recommendations.iloc[0] if not recommendations.empty else None,
            "explanation": explanation,
        }

        logger.info("Recommendation complete.")
        return result
