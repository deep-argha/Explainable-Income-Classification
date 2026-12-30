from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import (
    COLUMN_NAMES,
    DATA_DIR,
    load_adult_data,
    validate_dataset_schema,
    validate_target_values,
)


def test_expected_column_names():
    train_df, test_df = load_adult_data(DATA_DIR)

    assert list(train_df.columns) == COLUMN_NAMES
    assert list(test_df.columns) == COLUMN_NAMES


def test_train_test_schema_equality():
    train_df, test_df = load_adult_data(DATA_DIR)

    assert train_df.columns.equals(test_df.columns)
    assert train_df.shape[1] == 15
    assert test_df.shape[1] == 15


def test_adult_test_target_normalization():
    _, test_df = load_adult_data(DATA_DIR)

    assert set(test_df["income"].unique()) <= {"<=50K", ">50K"}
    assert "<=50K." not in test_df["income"].unique()
    assert ">50K." not in test_df["income"].unique()


def test_missing_value_conversion():
    train_df, test_df = load_adult_data(DATA_DIR)

    assert train_df.isna().sum().sum() > 0
    assert test_df.isna().sum().sum() > 0
    assert "?" not in str(train_df.to_numpy())
    assert "?" not in str(test_df.to_numpy())


def test_numeric_dtype_conversion():
    train_df, _ = load_adult_data(DATA_DIR)

    for col in [
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ]:
        assert pd.api.types.is_numeric_dtype(train_df[col])


def test_target_validation():
    train_df, test_df = load_adult_data(DATA_DIR)

    validate_target_values(train_df)
    validate_target_values(test_df)


def test_malformed_schema_detection():
    malformed = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    with pytest.raises(ValueError):
        validate_dataset_schema(malformed, "train")
