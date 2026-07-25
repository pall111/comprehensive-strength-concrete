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

from src.modeling.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE

logger = logging.getLogger(__name__)


def build_preprocessing_pipeline(
    features: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for feature preprocessing.

    Applies StandardScaler to all numeric features. Easily extensible
    to add polynomial features, encoding, etc.

    Parameters
    ----------
    features : list of str, optional
        Feature column names. Defaults to config.FEATURES.

    Returns
    -------
    ColumnTransformer
        Fitted-ready preprocessing transformer.
    """
    if features is None:
        features = FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), features),
        ],
        remainder="drop",
    )

    logger.info("Preprocessing pipeline built for features: %s", features)
    return preprocessor


def prepare_data(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    target: Optional[str] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split DataFrame into train/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with features and target.
    features : list of str, optional
        Feature column names.
    target : str, optional
        Target column name.
    test_size : float, optional
        Fraction for test set (default from config).
    random_state : int, optional
        Random seed for reproducibility.

    Returns
    -------
    tuple of (X_train, X_test, y_train, y_test)
        Split data as DataFrames/Series.

    Raises
    ------
    ValueError
        If required columns are missing from the DataFrame.
    """
    if features is None:
        features = FEATURES
    if target is None:
        target = TARGET
    if test_size is None:
        test_size = TEST_SIZE
    if random_state is None:
        random_state = RANDOM_STATE

    # Validate columns exist
    required = features + [target]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")

    # Drop rows with NaN in features or target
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
        "Data split: train=%d, test=%d (%.0f%% test)",
        len(X_train), len(X_test), test_size * 100,
    )
    return X_train, X_test, y_train, y_test
