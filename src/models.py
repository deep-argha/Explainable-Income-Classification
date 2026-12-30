"""Model definitions and training utilities for classical machine learning experiments.

This module provides factory functions and utilities for training and prediction
using classical ML models on the Adult Income dataset.

Key design principles:
- Models are wrapped in sklearn Pipelines with preprocessing to prevent data leakage.
- All models use fixed random_state for reproducibility.
- No hyperparameter tuning is performed at this stage.
- Predictions and probabilities are exposed for evaluation and explainability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

RANDOM_STATE = 42


def build_logistic_regression() -> LogisticRegression:
    """Build a Logistic Regression classifier with stable defaults.
    
    Returns
    -------
    LogisticRegression
        A configured but unfitted Logistic Regression estimator.
    """
    return LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )


def build_random_forest() -> RandomForestClassifier:
    """Build a Random Forest classifier with stable defaults.
    
    Returns
    -------
    RandomForestClassifier
        A configured but unfitted Random Forest estimator.
    """
    return RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_depth=None,
    )


def build_model_pipeline(model: Any) -> Pipeline:
    """Wrap a sklearn estimator in a Pipeline with preprocessing.
    
    This ensures preprocessing is fit only on training data and applied
    consistently to all splits, preventing data leakage.
    
    Parameters
    ----------
    model : estimator
        A sklearn-compatible estimator (e.g., LogisticRegression, RandomForest).
    
    Returns
    -------
    Pipeline
        A Pipeline combining preprocessing and the model.
    """
    preprocessor = build_preprocessor()
    
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def train_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Fit a preprocessing + model pipeline on training data.
    
    Parameters
    ----------
    pipeline : Pipeline
        The unfitted pipeline.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target (0/1 encoded).
    
    Returns
    -------
    Pipeline
        The fitted pipeline.
    """
    if not isinstance(y_train, pd.Series):
        y_train = pd.Series(y_train)
    
    if y_train.dtype != int or set(y_train.unique()) != {0, 1}:
        raise ValueError("Target must be encoded as 0/1 integers.")
    
    pipeline.fit(X_train, y_train)
    
    return pipeline


def predict_class(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Predict class labels (0 or 1).
    
    Parameters
    ----------
    pipeline : Pipeline
        A fitted pipeline.
    X : pd.DataFrame
        Features to predict.
    
    Returns
    -------
    np.ndarray
        Array of predicted class labels (0 or 1).
    """
    return pipeline.predict(X)


def predict_probabilities(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Predict class probabilities.
    
    Returns the probability of the positive class (1).
    
    Parameters
    ----------
    pipeline : Pipeline
        A fitted pipeline.
    X : pd.DataFrame
        Features to predict.
    
    Returns
    -------
    np.ndarray
        Array of probabilities for the positive class.
    """
    proba = pipeline.predict_proba(X)
    
    if proba.shape[1] != 2:
        raise ValueError("Expected binary classification; got {proba.shape[1]} classes.")
    
    return proba[:, 1]
