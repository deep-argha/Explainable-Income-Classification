"""Preprocessing utilities for the Adult Income dataset.

This module provides feature engineering, scaling, encoding, and imputation
for classical machine learning models trained on the UCI Adult dataset.

Key design decisions:
- All preprocessing is handled through sklearn Pipeline/ColumnTransformer
- Statistics and categories are learned ONLY from training data
- The same fitted preprocessor is reused for validation and test splits
- Feature names are preserved after transformation for interpretability
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

TARGET_COLUMN = "income"

VALID_TARGET_VALUES = {"<=50K", ">50K"}

TARGET_MAPPING = {
    "<=50K": 0,
    ">50K": 1,
}


def get_feature_columns() -> tuple[list[str], list[str]]:
    """Return the numeric and categorical feature lists for the Adult dataset."""
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def split_features_target(frame: pd.DataFrame, target_column: str = TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target from a DataFrame.

    Parameters
    ----------
    frame : pd.DataFrame
        The full dataset with features and target.
    target_column : str
        Name of the target column. Default is 'income'.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        A tuple of (features_df, target_series) where target_series is NOT yet converted to 0/1.
    """
    if target_column not in frame.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    if frame.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    features = frame.drop(columns=[target_column])
    target = frame[target_column]

    return features, target


def normalize_target_value(value: Any) -> str:
    """Normalize a target value to the canonical UCI Adult format.

    Handles trailing whitespace and periods that may appear in raw test files.

    Parameters
    ----------
    value : Any
        The raw target value (typically a string or NaN).

    Returns
    -------
    str
        The normalized value (e.g., '<=50K' or '>50K').

    Raises
    ------
    ValueError
        If the value cannot be normalized to a valid target.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError(f"Missing target value: {value!r}. Target must not be NaN.")

    normalized = str(value).strip().rstrip(".")

    if normalized not in VALID_TARGET_VALUES:
        raise ValueError(
            f"Invalid target value: {normalized!r}. "
            f"Allowed values are {sorted(VALID_TARGET_VALUES)}."
        )

    return normalized


def encode_target(target_series: pd.Series) -> pd.Series:
    """Convert income target from string labels to binary 0/1.

    Parameters
    ----------
    target_series : pd.Series
        Series with values '<=50K' or '>50K'.

    Returns
    -------
    pd.Series
        Binary series with values 0 or 1.

    Raises
    ------
    ValueError
        If target contains unexpected or missing values.
    """
    if target_series.isna().any():
        raise ValueError("Target contains missing values (NaN). Cannot encode.")

    normalized = target_series.apply(normalize_target_value)
    encoded = normalized.map(TARGET_MAPPING)

    if encoded.isna().any():
        raise ValueError("Target encoding produced NaN values. Check for invalid labels.")

    return encoded.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Build a ColumnTransformer for the Adult dataset.

    Returns a single transformer object that:
    - Imputes numeric features with median
    - Scales numeric features to approximately zero mean and unit variance
    - Imputes missing categorical values as "missing"
    - One-hot encodes categorical features
    - Preserves feature names after transformation

    Returns
    -------
    ColumnTransformer
        A fully configured transformer ready to fit on training data.
    """
    numeric_pipeline = Pipeline(
        [
            ("impute_numeric", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("impute_categorical", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract transformed feature names from a fitted ColumnTransformer.

    Works with the current scikit-learn version and preserves meaningful names
    such as 'age', 'workclass_Private', 'education_Bachelors', etc.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        A fitted ColumnTransformer.

    Returns
    -------
    list[str]
        List of transformed feature names.

    Raises
    ------
    ValueError
        If the preprocessor is not fitted or has an unexpected structure.
    """
    if not hasattr(preprocessor, "transformers_"):
        raise ValueError("Preprocessor has not been fitted yet.")

    feature_names: list[str] = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "numeric":
            feature_names.extend(columns)

        elif name == "categorical":
            if hasattr(transformer, "named_steps"):
                onehot_step = transformer.named_steps.get("onehot")
                if onehot_step is not None and hasattr(onehot_step, "get_feature_names_out"):
                    encoded_names = onehot_step.get_feature_names_out(columns)
                    feature_names.extend(encoded_names)
                else:
                    raise ValueError("OneHotEncoder does not support get_feature_names_out.")
            else:
                raise ValueError("Categorical pipeline is not a Pipeline object.")

    if len(feature_names) == 0:
        raise ValueError("No feature names were extracted from the preprocessor.")

    return feature_names


def build_preprocessing_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit a complete preprocessing pipeline on training data and return encoded outputs.

    This is a convenience function that:
    1. Builds a ColumnTransformer
    2. Fits it ONLY on X_train
    3. Transforms X_train
    4. Returns the preprocessor and the transformed train data

    The preprocessor object can later be used to transform validation/test data
    without refitting.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target (raw string labels, not yet encoded to 0/1).

    Returns
    -------
    tuple[ColumnTransformer, np.ndarray, np.ndarray]
        A tuple of (fitted_preprocessor, X_train_transformed, y_train_encoded).
    """
    if X_train.empty or y_train.empty:
        raise ValueError("Training data is empty.")

    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train have different lengths.")

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train)
    y_encoded = encode_target(y_train)

    return preprocessor, X_transformed, y_encoded


if __name__ == "__main__":
    from src.data_loader import load_adult_data

    train_df, test_df = load_adult_data()

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    preprocessor, X_train_transformed, y_train_encoded = build_preprocessing_pipeline(X_train, y_train)
    X_test_transformed = preprocessor.transform(X_test)
    y_test_encoded = encode_target(y_test)

    feature_names = get_feature_names(preprocessor)

    print("Train shape:", X_train.shape)
    print("Train transformed shape:", X_train_transformed.shape)
    print("Test transformed shape:", X_test_transformed.shape)
    print("Total features:", len(feature_names))
    print("First 10 feature names:", feature_names[:10])
    print("Train NaN count:", np.isnan(X_train_transformed).sum())
    print("Test NaN count:", np.isnan(X_test_transformed).sum())
    print("Train/test feature match:", X_train_transformed.shape[1] == X_test_transformed.shape[1])
