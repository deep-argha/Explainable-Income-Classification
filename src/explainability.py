"""
Explainability utilities for the Explainable Machine Learning System.

This module provides SHAP-based explanation utilities for tree-based models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap


def build_tree_explainer(model_pipeline: Any) -> shap.TreeExplainer:
    """
    Build a SHAP TreeExplainer from a fitted model pipeline.

    Parameters
    ----------
    model_pipeline : fitted sklearn Pipeline
        Pipeline containing a fitted tree-based estimator in the "model" step.

    Returns
    -------
    shap.TreeExplainer
        SHAP TreeExplainer for the underlying tree model.
    """
    if "model" not in model_pipeline.named_steps:
        raise ValueError("Model pipeline must contain a 'model' step.")

    model = model_pipeline.named_steps["model"]

    return shap.TreeExplainer(model)


def transform_for_explanation(
    model_pipeline: Any,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    Transform raw feature data using the fitted preprocessing stage.

    Parameters
    ----------
    model_pipeline : fitted sklearn Pipeline
        Pipeline containing the fitted "preprocessor" step.

    X : pandas.DataFrame
        Raw feature dataframe.

    Returns
    -------
    numpy.ndarray
        Model-ready transformed feature matrix.
    """
    if "preprocessor" not in model_pipeline.named_steps:
        raise ValueError("Model pipeline must contain a 'preprocessor' step.")

    preprocessor = model_pipeline.named_steps["preprocessor"]

    return preprocessor.transform(X)


def normalize_binary_shap_values(
    shap_values: Any,
) -> np.ndarray:
    """
    Normalize SHAP output to a 2D array representing class-1 contributions.

    SHAP can return different structures depending on the SHAP version
    and model type. For binary classification, this function selects
    the class-1 contribution when a class dimension is present.

    Parameters
    ----------
    shap_values : Any
        Raw output returned by TreeExplainer.shap_values().

    Returns
    -------
    numpy.ndarray
        Array with shape (samples, features).
    """
    if isinstance(shap_values, list):
        if len(shap_values) != 2:
            raise ValueError(
                "Expected two SHAP arrays for binary classification."
            )

        shap_values = np.asarray(shap_values[1])

    else:
        shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        # Typical shape for binary classifiers in newer SHAP versions:
        # (samples, features, classes)
        if shap_values.shape[-1] != 2:
            raise ValueError(
                "Expected a binary classification SHAP output with "
                "two classes."
            )

        shap_values = shap_values[:, :, 1]

    if shap_values.ndim != 2:
        raise ValueError(
            f"Expected a 2D SHAP array after normalization, "
            f"got shape {shap_values.shape}."
        )

    return shap_values


def compute_shap_values(
    explainer: shap.TreeExplainer,
    X_transformed: np.ndarray,
) -> np.ndarray:
    """
    Compute normalized SHAP values for transformed input data.

    Parameters
    ----------
    explainer : shap.TreeExplainer
        Fitted TreeExplainer.

    X_transformed : numpy.ndarray
        Model-ready feature matrix.

    Returns
    -------
    numpy.ndarray
        SHAP values for the positive/high-income class.
    """
    raw_shap_values = explainer.shap_values(X_transformed)

    return normalize_binary_shap_values(raw_shap_values)


def get_class_one_base_value(
    explainer: shap.TreeExplainer,
) -> float:
    """
    Get the expected/base value for the positive class.

    For a binary classification model, TreeExplainer typically exposes
    one expected value per class. The second value corresponds to class 1.

    Parameters
    ----------
    explainer : shap.TreeExplainer
        Fitted TreeExplainer.

    Returns
    -------
    float
        Expected model output for class 1.
    """
    expected_value = np.asarray(explainer.expected_value)

    if expected_value.ndim == 0:
        return float(expected_value)

    if expected_value.size == 1:
        return float(expected_value.reshape(-1)[0])

    return float(expected_value.reshape(-1)[1])


def create_shap_explanation(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str],
    base_value: float,
) -> shap.Explanation:
    """
    Create a SHAP Explanation object using the correct base value.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values with shape (samples, features).

    X_transformed : numpy.ndarray
        Transformed feature matrix.

    feature_names : list[str]
        Names corresponding to transformed features.

    base_value : float
        Expected/base model output for class 1.

    Returns
    -------
    shap.Explanation
        SHAP explanation object suitable for SHAP plots.
    """
    shap_values = np.asarray(shap_values)
    X_transformed = np.asarray(X_transformed)

    if shap_values.ndim != 2:
        raise ValueError("shap_values must be a 2D array.")

    if X_transformed.ndim != 2:
        raise ValueError("X_transformed must be a 2D array.")

    if shap_values.shape != X_transformed.shape:
        raise ValueError(
            "SHAP values and transformed data must have identical shapes. "
            f"Got SHAP {shap_values.shape} and data {X_transformed.shape}."
        )

    if len(feature_names) != shap_values.shape[1]:
        raise ValueError(
            "Number of feature names must match the number of transformed "
            f"features. Got {len(feature_names)} names for "
            f"{shap_values.shape[1]} features."
        )

    base_values = np.full(
        shap_values.shape[0],
        float(base_value),
        dtype=float,
    )

    return shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X_transformed,
        feature_names=feature_names,
    )


def get_global_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Calculate global feature importance using mean absolute SHAP value.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values with shape (samples, features).

    feature_names : list[str]
        Names of transformed features.

    Returns
    -------
    pandas.DataFrame
        Features ranked by mean absolute SHAP value.
    """
    shap_values = np.asarray(shap_values)

    if shap_values.ndim != 2:
        raise ValueError("shap_values must be a 2D array.")

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            "Feature-name count does not match SHAP feature count."
        )

    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    )

    return importance.sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)


def get_top_features(
    importance_df: pd.DataFrame,
    n: int = 15,
) -> pd.DataFrame:
    """
    Extract the top N features by mean absolute SHAP value.

    Parameters
    ----------
    importance_df : pandas.DataFrame
        DataFrame returned by get_global_feature_importance().

    n : int
        Number of top features to return. Default is 15.

    Returns
    -------
    pandas.DataFrame
        Top N features sorted by mean absolute SHAP value.
    """
    if n <= 0:
        raise ValueError("n must be greater than zero.")

    required_columns = {"feature", "mean_abs_shap"}

    if not required_columns.issubset(importance_df.columns):
        raise ValueError(
            "importance_df must contain 'feature' and "
            "'mean_abs_shap' columns."
        )

    return importance_df.head(n).copy()


def explain_single_prediction(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str],
    index: int,
    base_value: float,
) -> shap.Explanation:
    """
    Create a SHAP Explanation for one prediction.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values for all explained samples.

    X_transformed : numpy.ndarray
        Transformed feature matrix.

    feature_names : list[str]
        Names of transformed features.

    index : int
        Row index within the explained sample.

    base_value : float or array-like
        Expected/base model output for class 1.

        A scalar is applied to the selected sample. If an array is
        provided, the value corresponding to the selected sample index
        is used.

    Returns
    -------
    shap.Explanation
        Single-row SHAP explanation.
    """
    shap_values = np.asarray(shap_values)
    X_transformed = np.asarray(X_transformed)
    base_values = np.asarray(base_value)

    if index < 0 or index >= len(shap_values):
        raise IndexError(
            f"Index {index} is outside the available SHAP sample range."
        )

    if index >= len(X_transformed):
        raise IndexError(
            f"Index {index} is outside the available transformed-data "
            "sample range."
        )

    if base_values.ndim == 0:
        selected_base_value = float(base_values)
    else:
        if index >= len(base_values):
            raise IndexError(
                f"Index {index} is outside the available base-value "
                "sample range."
            )

        selected_base_value = float(base_values[index])

    explanation = create_shap_explanation(
        shap_values=shap_values[index:index + 1],
        X_transformed=X_transformed[index:index + 1],
        feature_names=feature_names,
        base_value=selected_base_value,
    )

    return explanation