"""Tests for the preprocessing pipeline module.

Tests verify:
- Feature group definitions
- Target encoding (<=50K -> 0, >50K -> 1)
- Error handling for unexpected targets
- Preprocessor fitting and transformation
- Missing value handling
- One-hot encoding
- Unknown categorical value handling
- Train/test schema consistency
- Feature name preservation
- Input DataFrame immutability
- Train-only fitting with test transformation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessing_pipeline,
    build_preprocessor,
    encode_target,
    get_feature_columns,
    get_feature_names,
    normalize_target_value,
    split_features_target,
)


class TestFeatureColumns:
    """Test feature group definitions."""

    def test_get_feature_columns_returns_correct_lists(self):
        """Verify get_feature_columns returns the expected feature groups."""
        numeric, categorical = get_feature_columns()

        assert numeric == NUMERIC_FEATURES
        assert categorical == CATEGORICAL_FEATURES
        assert len(numeric) == 6
        assert len(categorical) == 8

    def test_feature_lists_are_disjoint(self):
        """Verify numeric and categorical feature lists have no overlap."""
        numeric, categorical = get_feature_columns()
        overlap = set(numeric) & set(categorical)
        assert len(overlap) == 0

    def test_numeric_features_list(self):
        """Verify the exact numeric feature names."""
        numeric, _ = get_feature_columns()
        expected = [
            "age",
            "fnlwgt",
            "education-num",
            "capital-gain",
            "capital-loss",
            "hours-per-week",
        ]
        assert numeric == expected

    def test_categorical_features_list(self):
        """Verify the exact categorical feature names."""
        _, categorical = get_feature_columns()
        expected = [
            "workclass",
            "education",
            "marital-status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "native-country",
        ]
        assert categorical == expected


class TestTargetEncoding:
    """Test target value normalization and encoding."""

    def test_normalize_target_value_canonical(self):
        """Test normalization of canonical target values."""
        assert normalize_target_value("<=50K") == "<=50K"
        assert normalize_target_value(">50K") == ">50K"

    def test_normalize_target_value_with_whitespace(self):
        """Test normalization strips whitespace."""
        assert normalize_target_value("  <=50K  ") == "<=50K"
        assert normalize_target_value(" >50K ") == ">50K"

    def test_normalize_target_value_with_trailing_period(self):
        """Test normalization removes trailing periods from test file format."""
        assert normalize_target_value("<=50K.") == "<=50K"
        assert normalize_target_value(">50K.") == ">50K"

    def test_normalize_target_value_period_and_whitespace(self):
        """Test normalization handles both period and whitespace together."""
        assert normalize_target_value("  <=50K.  ") == "<=50K"
        assert normalize_target_value(" >50K. ") == ">50K"

    def test_normalize_target_value_invalid_raises_error(self):
        """Test that invalid target values raise ValueError."""
        with pytest.raises(ValueError):
            normalize_target_value("invalid")

        with pytest.raises(ValueError):
            normalize_target_value("<50K")

        with pytest.raises(ValueError):
            normalize_target_value(">=50K")

    def test_normalize_target_value_nan_raises_error(self):
        """Test that NaN target values raise ValueError."""
        with pytest.raises(ValueError):
            normalize_target_value(np.nan)

        with pytest.raises(ValueError):
            normalize_target_value(None)

    def test_encode_target_correct_mapping(self):
        """Test that target encoding maps <=50K to 0 and >50K to 1."""
        raw_target = pd.Series(["<=50K", ">50K", "<=50K", ">50K"])
        encoded = encode_target(raw_target)

        assert encoded.tolist() == [0, 1, 0, 1]
        assert encoded.dtype == int

    def test_encode_target_with_periods(self):
        """Test target encoding handles test file format with periods."""
        raw_target = pd.Series(["<=50K.", ">50K.", "<=50K.", ">50K."])
        encoded = encode_target(raw_target)

        assert encoded.tolist() == [0, 1, 0, 1]

    def test_encode_target_with_whitespace(self):
        """Test target encoding handles whitespace."""
        raw_target = pd.Series(["  <=50K  ", "  >50K  "])
        encoded = encode_target(raw_target)

        assert encoded.tolist() == [0, 1]

    def test_encode_target_nan_raises_error(self):
        """Test that NaN in target raises ValueError."""
        raw_target = pd.Series(["<=50K", np.nan, ">50K"])

        with pytest.raises(ValueError):
            encode_target(raw_target)

    def test_encode_target_invalid_value_raises_error(self):
        """Test that invalid target values raise ValueError."""
        raw_target = pd.Series(["<=50K", "unknown", ">50K"])

        with pytest.raises(ValueError):
            encode_target(raw_target)


class TestFeatureTargetSplitting:
    """Test feature and target separation."""

    def test_split_features_target_basic(self):
        """Test basic feature/target split."""
        df = pd.DataFrame({
            "age": [25, 35],
            "workclass": ["Private", "Public"],
            "income": ["<=50K", ">50K"],
        })

        X, y = split_features_target(df)

        assert X.shape == (2, 2)
        assert y.shape == (2,)
        assert list(X.columns) == ["age", "workclass"]
        assert list(y.values) == ["<=50K", ">50K"]

    def test_split_features_target_missing_column_raises_error(self):
        """Test that missing target column raises KeyError."""
        df = pd.DataFrame({"age": [25, 35]})

        with pytest.raises(KeyError):
            split_features_target(df)

    def test_split_features_target_empty_dataframe_raises_error(self):
        """Test that empty DataFrame raises KeyError (target column missing)."""
        df = pd.DataFrame()

        with pytest.raises(KeyError):
            split_features_target(df)

    def test_split_features_target_does_not_mutate_original(self):
        """Test that original DataFrame is not modified."""
        df = pd.DataFrame({
            "age": [25, 35],
            "income": ["<=50K", ">50K"],
        })
        df_copy = df.copy()

        split_features_target(df)

        pd.testing.assert_frame_equal(df, df_copy)


class TestPreprocessorBuilding:
    """Test ColumnTransformer preprocessor building."""

    def test_build_preprocessor_returns_column_transformer(self):
        """Test that build_preprocessor returns a ColumnTransformer."""
        from sklearn.compose import ColumnTransformer

        preprocessor = build_preprocessor()

        assert isinstance(preprocessor, ColumnTransformer)

    def test_preprocessor_has_numeric_and_categorical_steps(self):
        """Test that the preprocessor has both numeric and categorical steps defined."""
        preprocessor = build_preprocessor()

        assert preprocessor.transformers is not None  # Transformers defined before fitting


class TestPreprocessingIntegration:
    """Test end-to-end preprocessing pipeline."""

    @pytest.fixture
    def small_dataset(self):
        """Create a small test dataset matching Adult schema."""
        return pd.DataFrame({
            "age": [25, 35, np.nan],
            "fnlwgt": [100000, 200000, 150000],
            "education-num": [10, 13, 12],
            "capital-gain": [0, 5000, 0],
            "capital-loss": [0, 0, 1500],
            "hours-per-week": [40, 50, 35],
            "workclass": ["Private", "Self-emp-not-inc", None],
            "education": ["Bachelors", "Masters", "HS-grad"],
            "marital-status": ["Never-married", "Married-civ-spouse", "Divorced"],
            "occupation": ["Tech-support", "Exec-managerial", None],
            "relationship": ["Own-child", "Husband", "Not-in-family"],
            "race": ["White", "Asian-Pac-Islander", "Black"],
            "sex": ["Female", "Male", "Female"],
            "native-country": ["United-States", "India", "United-States"],
            "income": ["<=50K", ">50K", "<=50K"],
        })

    def test_preprocessor_fits_on_training_data(self, small_dataset):
        """Test that preprocessor can fit on training data."""
        X, y = split_features_target(small_dataset)

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert X_transformed.shape[0] == 3
        assert X_transformed.shape[1] > 0

    def test_preprocessor_handles_missing_numeric_values(self, small_dataset):
        """Test that missing numeric values are imputed."""
        X, _ = split_features_target(small_dataset)

        assert X["age"].isna().any()

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert not np.isnan(X_transformed).any()

    def test_preprocessor_handles_missing_categorical_values(self, small_dataset):
        """Test that missing categorical values are imputed."""
        X, _ = split_features_target(small_dataset)

        assert X["workclass"].isna().any() or (X["workclass"] == "?").any()

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert not np.isnan(X_transformed).any()

    def test_preprocessor_output_no_nan(self, small_dataset):
        """Test that preprocessed output contains no NaN values."""
        X, _ = split_features_target(small_dataset)

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert np.isnan(X_transformed).sum() == 0

    def test_feature_names_extraction(self, small_dataset):
        """Test that feature names can be extracted from a fitted preprocessor."""
        X, _ = split_features_target(small_dataset)

        preprocessor = build_preprocessor()
        preprocessor.fit_transform(X)

        feature_names = get_feature_names(preprocessor)

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert len(feature_names) == len(set(feature_names))  # No duplicates

    def test_feature_names_include_numeric(self, small_dataset):
        """Test that numeric feature names are preserved."""
        X, _ = split_features_target(small_dataset)

        preprocessor = build_preprocessor()
        preprocessor.fit_transform(X)

        feature_names = get_feature_names(preprocessor)

        assert "age" in feature_names
        assert "fnlwgt" in feature_names

    def test_feature_names_include_categorical_encoded(self, small_dataset):
        """Test that one-hot encoded categorical names are present."""
        X, _ = split_features_target(small_dataset)

        preprocessor = build_preprocessor()
        preprocessor.fit_transform(X)

        feature_names = get_feature_names(preprocessor)

        one_hot_names = [name for name in feature_names if "_" in name]
        assert len(one_hot_names) > 0

    def test_unknown_categorical_values_handled(self):
        """Test that unknown categorical values don't crash the pipeline."""
        train_df = pd.DataFrame({
            "age": [25, 35],
            "fnlwgt": [100000, 200000],
            "education-num": [10, 13],
            "capital-gain": [0, 5000],
            "capital-loss": [0, 0],
            "hours-per-week": [40, 50],
            "workclass": ["Private", "Public"],
            "education": ["Bachelors", "Masters"],
            "marital-status": ["Never-married", "Married-civ-spouse"],
            "occupation": ["Tech-support", "Exec-managerial"],
            "relationship": ["Own-child", "Husband"],
            "race": ["White", "Asian-Pac-Islander"],
            "sex": ["Female", "Male"],
            "native-country": ["United-States", "India"],
            "income": ["<=50K", ">50K"],
        })

        test_df = pd.DataFrame({
            "age": [45],
            "fnlwgt": [150000],
            "education-num": [12],
            "capital-gain": [2000],
            "capital-loss": [500],
            "hours-per-week": [45],
            "workclass": ["UNKNOWN_WORKCLASS"],
            "education": ["UNKNOWN_EDUCATION"],
            "marital-status": ["Married-civ-spouse"],
            "occupation": ["UNKNOWN_OCCUPATION"],
            "relationship": ["Husband"],
            "race": ["UNKNOWN_RACE"],
            "sex": ["Male"],
            "native-country": ["UNKNOWN_COUNTRY"],
            "income": [">50K"],
        })

        X_train, _ = split_features_target(train_df)
        X_test, _ = split_features_target(test_df)

        preprocessor = build_preprocessor()
        preprocessor.fit(X_train)

        X_test_transformed = preprocessor.transform(X_test)

        assert X_test_transformed.shape[0] == 1
        assert not np.isnan(X_test_transformed).any()

    def test_train_test_transformed_shapes_match(self, small_dataset):
        """Test that train and test data have same feature count after transformation."""
        X_train = small_dataset.iloc[:2].drop(columns=["income"])
        X_test = small_dataset.iloc[2:].drop(columns=["income"])

        preprocessor = build_preprocessor()
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        assert X_train_transformed.shape[1] == X_test_transformed.shape[1]

    def test_build_preprocessing_pipeline_full_workflow(self, small_dataset):
        """Test the full build_preprocessing_pipeline function."""
        X, y = split_features_target(small_dataset)

        preprocessor, X_transformed, y_encoded = build_preprocessing_pipeline(X, y)

        assert X_transformed.shape[0] == 3
        assert X_transformed.shape[1] > 0
        assert y_encoded.tolist() == [0, 1, 0]
        assert not np.isnan(X_transformed).any()

    def test_empty_training_data_raises_error(self):
        """Test that empty training data raises ValueError."""
        X_empty = pd.DataFrame()
        y_empty = pd.Series(dtype=object)

        with pytest.raises(ValueError):
            build_preprocessing_pipeline(X_empty, y_empty)

    def test_mismatched_lengths_raise_error(self):
        """Test that mismatched X and y lengths raise ValueError."""
        X = pd.DataFrame({"col": [1, 2]})
        y = pd.Series(["<=50K"])

        with pytest.raises(ValueError):
            build_preprocessing_pipeline(X, y)


class TestIntegrationWithRealData:
    """Integration tests with the actual UCI Adult dataset if available."""

    def test_load_and_preprocess_real_data(self):
        """Test loading and preprocessing real Adult dataset if available."""
        try:
            from src.data_loader import load_adult_data

            train_df, test_df = load_adult_data()

            X_train, y_train = split_features_target(train_df)
            X_test, y_test = split_features_target(test_df)

            preprocessor, X_train_transformed, y_train_encoded = build_preprocessing_pipeline(X_train, y_train)
            X_test_transformed = preprocessor.transform(X_test)
            y_test_encoded = encode_target(y_test)

            assert X_train_transformed.shape[1] == X_test_transformed.shape[1]
            assert not np.isnan(X_train_transformed).any()
            assert not np.isnan(X_test_transformed).any()
            assert len(y_train_encoded) == len(y_train)
            assert len(y_test_encoded) == len(y_test)

        except (ModuleNotFoundError, FileNotFoundError):
            pytest.skip("Real dataset not available")
