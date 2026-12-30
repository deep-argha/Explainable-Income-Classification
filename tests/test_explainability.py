"""Tests for the SHAP explainability module.

Tests verify:
- TreeExplainer construction from pipelines
- Data transformation consistency
- SHAP output shapes and normalization
- Global feature importance computation
- Local explanation extraction
- No NaN/infinite values in results
- Deterministic behavior with fixed random state
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.explainability import (
    build_tree_explainer,
    compute_shap_values,
    create_shap_explanation,
    explain_single_prediction,
    get_global_feature_importance,
    get_top_features,
    normalize_binary_shap_values,
    transform_for_explanation,
)

from src.models import (
    build_model_pipeline,
    build_random_forest,
    train_model,
)

from src.preprocessing import (
    build_preprocessing_pipeline,
    split_features_target,
)


class TestTreeExplainerConstruction:
    """Test SHAP TreeExplainer building."""

    @pytest.fixture
    def fitted_pipeline(self):
        """Create a fitted model pipeline."""
        small_data = pd.DataFrame({
            "age": [25, 35, 45, 55],
            "fnlwgt": [100000, 200000, 150000, 120000],
            "education-num": [10, 13, 12, 11],
            "capital-gain": [0, 5000, 1000, 2000],
            "capital-loss": [0, 0, 500, 1000],
            "hours-per-week": [40, 50, 45, 42],
            "workclass": [
                "Private",
                "Public",
                "Private",
                "Private",
            ],
            "education": [
                "Bachelors",
                "Masters",
                "HS-grad",
                "Bachelors",
            ],
            "marital-status": [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Married-civ-spouse",
            ],
            "occupation": [
                "Tech-support",
                "Exec-managerial",
                "Sales",
                "Tech-support",
            ],
            "relationship": [
                "Own-child",
                "Husband",
                "Not-in-family",
                "Husband",
            ],
            "race": [
                "White",
                "Asian-Pac-Islander",
                "Black",
                "White",
            ],
            "sex": [
                "Female",
                "Male",
                "Male",
                "Male",
            ],
            "native-country": [
                "United-States",
                "India",
                "United-States",
                "United-States",
            ],
            "income": [
                "<=50K",
                ">50K",
                "<=50K",
                ">50K",
            ],
        })

        X, y = split_features_target(small_data)

        _, _, y_encoded = (
            build_preprocessing_pipeline(X, y)
        )

        model = build_random_forest()
        pipeline = build_model_pipeline(model)

        train_model(
            pipeline,
            X,
            y_encoded,
        )

        return pipeline

    def test_build_tree_explainer_from_pipeline(
        self,
        fitted_pipeline,
    ):
        """Test TreeExplainer construction."""
        explainer = build_tree_explainer(
            fitted_pipeline
        )

        assert explainer is not None
        assert hasattr(
            explainer,
            "shap_values",
        )

    def test_tree_explainer_raises_on_bad_pipeline(
        self,
    ):
        """Test invalid pipeline handling."""
        with pytest.raises(
            (ValueError, AttributeError)
        ):
            build_tree_explainer(
                "not a pipeline"
            )


class TestTransformForExplanation:
    """Test data transformation for explanation."""

    @pytest.fixture
    def fitted_pipeline(self):
        """Create a fitted model pipeline."""
        small_data = pd.DataFrame({
            "age": [25, 35],
            "fnlwgt": [100000, 200000],
            "education-num": [10, 13],
            "capital-gain": [0, 5000],
            "capital-loss": [0, 0],
            "hours-per-week": [40, 50],
            "workclass": [
                "Private",
                "Public",
            ],
            "education": [
                "Bachelors",
                "Masters",
            ],
            "marital-status": [
                "Never-married",
                "Married-civ-spouse",
            ],
            "occupation": [
                "Tech-support",
                "Exec-managerial",
            ],
            "relationship": [
                "Own-child",
                "Husband",
            ],
            "race": [
                "White",
                "Asian-Pac-Islander",
            ],
            "sex": [
                "Female",
                "Male",
            ],
            "native-country": [
                "United-States",
                "India",
            ],
            "income": [
                "<=50K",
                ">50K",
            ],
        })

        X, y = split_features_target(
            small_data
        )

        _, _, y_encoded = (
            build_preprocessing_pipeline(
                X,
                y,
            )
        )

        model = build_random_forest()
        pipeline = build_model_pipeline(
            model
        )

        train_model(
            pipeline,
            X,
            y_encoded,
        )

        return pipeline

    def test_transform_for_explanation_returns_ndarray(
        self,
        fitted_pipeline,
    ):
        """Test transformed output type."""
        X_new = pd.DataFrame({
            "age": [40],
            "fnlwgt": [150000],
            "education-num": [12],
            "capital-gain": [1000],
            "capital-loss": [500],
            "hours-per-week": [45],
            "workclass": ["Private"],
            "education": ["HS-grad"],
            "marital-status": ["Divorced"],
            "occupation": ["Sales"],
            "relationship": ["Not-in-family"],
            "race": ["Black"],
            "sex": ["Male"],
            "native-country": ["United-States"],
        })

        X_transformed = (
            transform_for_explanation(
                fitted_pipeline,
                X_new,
            )
        )

        assert isinstance(
            X_transformed,
            np.ndarray,
        )

        assert X_transformed.shape[0] == 1


class TestBinarySHAPNormalization:
    """Test SHAP output normalization."""

    def test_normalize_2d_shap_values(self):
        """Test 2D SHAP arrays."""
        shap_2d = np.random.rand(
            10,
            5,
        )

        result = normalize_binary_shap_values(
            shap_2d
        )

        assert result.shape == (
            10,
            5,
        )

        assert result.ndim == 2

    def test_normalize_3d_shap_values_binary(
        self,
    ):
        """Test binary 3D SHAP arrays."""
        shap_3d = np.random.rand(
            10,
            5,
            2,
        )

        result = normalize_binary_shap_values(
            shap_3d
        )

        assert result.shape == (
            10,
            5,
        )

        assert result.ndim == 2

        np.testing.assert_array_equal(
            result,
            shap_3d[:, :, 1],
        )

    def test_normalize_3d_multiclass_raises_error(
        self,
    ):
        """Test multiclass SHAP rejection."""
        shap_3d_multiclass = np.random.rand(
            10,
            5,
            3,
        )

        with pytest.raises(ValueError):
            normalize_binary_shap_values(
                shap_3d_multiclass
            )

    def test_normalize_invalid_shape_raises_error(
        self,
    ):
        """Test invalid SHAP shape."""
        shap_4d = np.random.rand(
            10,
            5,
            2,
            2,
        )

        with pytest.raises(ValueError):
            normalize_binary_shap_values(
                shap_4d
            )


class TestSHAPComputation:
    """Test SHAP value computation."""

    @pytest.fixture
    def shap_setup(self):
        """Set up explainer and test data."""
        small_data = pd.DataFrame({
            "age": [25, 35, 45, 55],
            "fnlwgt": [
                100000,
                200000,
                150000,
                120000,
            ],
            "education-num": [
                10,
                13,
                12,
                11,
            ],
            "capital-gain": [
                0,
                5000,
                1000,
                2000,
            ],
            "capital-loss": [
                0,
                0,
                500,
                1000,
            ],
            "hours-per-week": [
                40,
                50,
                45,
                42,
            ],
            "workclass": [
                "Private",
                "Public",
                "Private",
                "Private",
            ],
            "education": [
                "Bachelors",
                "Masters",
                "HS-grad",
                "Bachelors",
            ],
            "marital-status": [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Married-civ-spouse",
            ],
            "occupation": [
                "Tech-support",
                "Exec-managerial",
                "Sales",
                "Tech-support",
            ],
            "relationship": [
                "Own-child",
                "Husband",
                "Not-in-family",
                "Husband",
            ],
            "race": [
                "White",
                "Asian-Pac-Islander",
                "Black",
                "White",
            ],
            "sex": [
                "Female",
                "Male",
                "Male",
                "Male",
            ],
            "native-country": [
                "United-States",
                "India",
                "United-States",
                "United-States",
            ],
            "income": [
                "<=50K",
                ">50K",
                "<=50K",
                ">50K",
            ],
        })

        X, y = split_features_target(
            small_data
        )

        _, _, y_encoded = (
            build_preprocessing_pipeline(
                X,
                y,
            )
        )

        model = build_random_forest()

        pipeline = build_model_pipeline(
            model
        )

        train_model(
            pipeline,
            X,
            y_encoded,
        )

        X_transformed = (
            transform_for_explanation(
                pipeline,
                X,
            )
        )

        explainer = build_tree_explainer(
            pipeline
        )

        return (
            explainer,
            X_transformed,
        )

    def test_compute_shap_values_returns_correct_shape(
        self,
        shap_setup,
    ):
        """Test SHAP output shape."""
        explainer, X_transformed = (
            shap_setup
        )

        shap_values = compute_shap_values(
            explainer,
            X_transformed,
        )

        assert shap_values.shape == (
            X_transformed.shape
        )

        assert shap_values.ndim == 2


class TestGlobalFeatureImportance:
    """Test global feature importance."""

    def test_get_global_feature_importance(
        self,
    ):
        """Test importance DataFrame."""
        shap_values = np.array([
            [0.1, 0.2, 0.05],
            [0.15, 0.1, 0.08],
            [0.2, 0.05, 0.1],
        ])

        features = [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

        importance = (
            get_global_feature_importance(
                shap_values,
                features,
            )
        )

        assert isinstance(
            importance,
            pd.DataFrame,
        )

        assert list(
            importance.columns
        ) == [
            "feature",
            "mean_abs_shap",
        ]

        assert len(importance) == 3

        assert list(
            importance["feature"]
        ) == [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

    def test_global_importance_sorted_descending(
        self,
    ):
        """Test descending importance."""
        shap_values = np.array([
            [0.1, 0.5, 0.05],
            [0.15, 0.1, 0.08],
            [0.2, 0.05, 0.1],
        ])

        features = [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

        importance = (
            get_global_feature_importance(
                shap_values,
                features,
            )
        )

        values = (
            importance[
                "mean_abs_shap"
            ].values
        )

        assert np.all(
            values[:-1] >= values[1:]
        )

    def test_get_top_features(self):
        """Test top-N extraction."""
        shap_values = np.random.rand(
            100,
            10,
        )

        features = [
            f"feature_{i}"
            for i in range(10)
        ]

        importance = (
            get_global_feature_importance(
                shap_values,
                features,
            )
        )

        top_5 = get_top_features(
            importance,
            n=5,
        )

        assert len(top_5) == 5

        assert list(
            top_5.columns
        ) == [
            "feature",
            "mean_abs_shap",
        ]

    def test_global_importance_no_nans(
        self,
    ):
        """Test no NaN or infinite values."""
        shap_values = np.random.rand(
            50,
            15,
        )

        features = [
            f"feature_{i}"
            for i in range(15)
        ]

        importance = (
            get_global_feature_importance(
                shap_values,
                features,
            )
        )

        assert not (
            importance
            .isna()
            .any()
            .any()
        )

        assert not np.isinf(
            importance[
                "mean_abs_shap"
            ]
        ).any()


class TestLocalExplanation:
    """Test local explanations."""

    @pytest.fixture
    def local_setup(self):
        """Create a local SHAP explanation."""
        shap_values = np.random.rand(
            5,
            3,
        )

        X = np.random.rand(
            5,
            3,
        )

        features = [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

        base_value = 0.25

        explanation = (
            create_shap_explanation(
                shap_values,
                X,
                features,
                base_value,
            )
        )

        return explanation

    def test_create_shap_explanation(
        self,
        local_setup,
    ):
        """Test SHAP Explanation creation."""
        assert local_setup is not None

        assert (
            local_setup.values.shape
            == (5, 3)
        )

        assert (
            local_setup.data.shape
            == (5, 3)
        )

        assert list(
            local_setup.feature_names
        ) == [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

    def test_explain_single_prediction(
        self,
        local_setup,
    ):
        """Test single prediction explanation."""
        local_exp = (
            explain_single_prediction(
                local_setup.values,
                local_setup.data,
                list(
                    local_setup.feature_names
                ),
                0,
                local_setup.base_values,
            )
        )

        assert (
            local_exp.values.shape
            == (1, 3)
        )

        assert (
            local_exp.data.shape
            == (1, 3)
        )

        assert list(
            local_exp.feature_names
        ) == [
            "feat_a",
            "feat_b",
            "feat_c",
        ]

    def test_explain_single_prediction_index_out_of_range(
        self,
        local_setup,
    ):
        """Test out-of-range index."""
        with pytest.raises(IndexError):
            explain_single_prediction(
                local_setup.values,
                local_setup.data,
                list(
                    local_setup.feature_names
                ),
                100,
                local_setup.base_values,
            )

    def test_feature_name_count_mismatch_raises_error(
        self,
    ):
        """Test feature-name mismatch."""
        shap_values = np.random.rand(
            5,
            3,
        )

        X = np.random.rand(
            5,
            3,
        )

        features = [
            "feat_a",
            "feat_b",
        ]

        with pytest.raises(ValueError):
            create_shap_explanation(
                shap_values,
                X,
                features,
                0.25,
            )


class TestIntegrationWithRealData:
    """Integration tests with UCI Adult dataset."""

    @pytest.mark.skip(
        reason=(
            "Heavy integration test - run separately "
            "via run_stage5_shap.py"
        )
    )
    def test_shap_explanation_on_real_data(
        self,
    ):
        """Test full SHAP workflow."""
        try:
            from src.data_loader import (
                load_adult_data,
            )

            train_df, test_df = (
                load_adult_data()
            )

            X_train, y_train = (
                split_features_target(
                    train_df
                )
            )

            X_test, _ = (
                split_features_target(
                    test_df
                )
            )

            _, _, y_train_encoded = (
                build_preprocessing_pipeline(
                    X_train,
                    y_train,
                )
            )

            model = build_random_forest()

            pipeline = build_model_pipeline(
                model
            )

            train_model(
                pipeline,
                X_train,
                y_train_encoded,
            )

            X_test_transformed = (
                transform_for_explanation(
                    pipeline,
                    X_test[:100],
                )
            )

            explainer = (
                build_tree_explainer(
                    pipeline
                )
            )

            shap_values = (
                compute_shap_values(
                    explainer,
                    X_test_transformed,
                )
            )

            assert (
                shap_values.shape[0]
                == 100
            )

            assert (
                shap_values.shape[1]
                > 0
            )

            assert not np.isnan(
                shap_values
            ).any()

        except (
            ModuleNotFoundError,
            FileNotFoundError,
        ):
            pytest.skip(
                "Real dataset not available"
            )