"""
Feature preprocessing pipeline for the ML module.

Builds a scikit-learn Pipeline/ColumnTransformer that handles scaling
and any necessary feature transformations before model training.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.config import ENGINEERED_FEATURES, FEATURES, RANDOM_STATE, TARGET, TEST_SIZE

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features from the base features.

    Adds interaction terms, polynomial terms, and domain-specific
    transformations to improve model performance.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least the base FEATURES columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional engineered columns.
    """
    df = df.copy()

    # Interaction terms
    df["WC_x_Age"] = df["Water_Cement_Ratio"] * df["Age"]
    df["Replacement_x_Age"] = df["Replacement_Percentage"] * df["Age"]
    df["Replacement_x_WC"] = df["Replacement_Percentage"] * df["Water_Cement_Ratio"]

    # Polynomial terms
    df["Age_squared"] = df["Age"] ** 2
    df["Replacement_squared"] = df["Replacement_Percentage"] ** 2

    # Domain-specific
    df["Sand_Percentage"] = 100.0 - df["Replacement_Percentage"]
    df["Log_Age"] = np.log1p(df["Age"])

    logger.info("Engineered %d additional features.", 7)
    return df


def build_preprocessing_pipeline(
    features: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for feature preprocessing.

    Applies StandardScaler to all numeric features.

    Parameters
    ----------
    features : list of str, optional
        Feature column names. Defaults to config.ENGINEERED_FEATURES.

    Returns
    -------
    ColumnTransformer
        Fitted-ready preprocessing transformer.
    """
    if features is None:
        features = ENGINEERED_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), features),
        ],
        remainder="drop",
    )

    logger.info("Preprocessing pipeline built for %d features: %s", len(features), features)
    return preprocessor


def prepare_data(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    target: Optional[str] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
    use_engineered: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split DataFrame into train/test sets with optional feature engineering.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with features and target.
    features : list of str, optional
        Feature column names. If use_engineered=True, uses ENGINEERED_FEATURES.
    target : str, optional
        Target column name.
    test_size : float, optional
        Fraction for test set (default from config).
    random_state : int, optional
        Random seed for reproducibility.
    use_engineered : bool
        Whether to add engineered features (default True).

    Returns
    -------
    tuple of (X_train, X_test, y_train, y_test)
        Split data as DataFrames/Series.

    Raises
    ------
    ValueError
        If required columns are missing from the DataFrame.
    """
    if target is None:
        target = TARGET
    if test_size is None:
        test_size = TEST_SIZE
    if random_state is None:
        random_state = RANDOM_STATE

    # Ensure base features exist
    base_required = FEATURES + [target]
    missing = [c for c in base_required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")

    # Aggregate to grouped means to eliminate specimen-level noise
    logger.info("Aggregating specimens to mix-level grouped means (collapsing replicates)...")
    df = df.groupby(FEATURES)[target].mean().reset_index()

    # Apply feature engineering
    if use_engineered:
        df = engineer_features(df)
        if features is None:
            features = ENGINEERED_FEATURES
    else:
        if features is None:
            features = FEATURES

    # Validate all feature columns exist
    missing_feats = [c for c in features if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing engineered features: {missing_feats}")

    # Drop rows with NaN in features or target
    required = features + [target]
    df_clean = df[required].dropna().reset_index(drop=True)
    if len(df_clean) < len(df):
        logger.warning(
            "Dropped %d rows with NaN values.", len(df) - len(df_clean)
        )

    X = df_clean[features]
    y = df_clean[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info(
        "Data split: train=%d, test=%d (%.0f%% test), features=%d",
        len(X_train), len(X_test), test_size * 100, len(features),
    )
    return X_train, X_test, y_train, y_test
