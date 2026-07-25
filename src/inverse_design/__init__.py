"""
Inverse Design package: AI-Based Concrete Mix Recommendation Engine.

Recommends optimal concrete mixes based on user-defined engineering
requirements using trained ML models and SHAP explainability.
"""

from src.inverse_design.cli import run_cli
from src.inverse_design.constraints import DesignConstraints
from src.inverse_design.explainer import explain_recommendation
from src.inverse_design.optimizer import load_trained_model, predict_candidates
from src.inverse_design.ranking import RankingWeights, rank_candidates
from src.inverse_design.recommender import MixRecommender
from src.inverse_design.report_generator import generate_report
from src.inverse_design.search import generate_candidates

__all__ = [
    "run_cli",
    "DesignConstraints",
    "MixRecommender",
    "RankingWeights",
    "generate_candidates",
    "load_trained_model",
    "predict_candidates",
    "rank_candidates",
    "explain_recommendation",
    "generate_report",
]
