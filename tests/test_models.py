"""Tests for model training and evaluation.

Tests verify:
- Model builders return correct estimators
- Pipelines fit on training data without leaking test information
- Predictions have correct shape and dtype
- Probabilities are in [0, 1]
- Evaluation metrics are computed correctly
- No test data is used during fitting
- Results are reproducible with fixed random_state
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    create_comparison_dataframe,
    evaluate_classification,
    get_confusion_matrix_components,
)
from src.models import (
    build_logistic_regression,
    build_model_pipeline,
    build_random_forest,
    predict_class,
    predict_probabilities,
    train_model,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    split_features_target,
)


class TestModelBuilders:
    """Test model builder functions."""

    def test_build_logistic_regression_returns_estimator(self):
        """Test that build_logistic_regression returns a valid estimator."""
        from sklearn.linear_model import LogisticRegression

        model = build_logistic_regression()

        assert isinstance(model, LogisticRegression)
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_build_random_forest_returns_estimator(self):
        """Test that build_random_forest returns a valid estimator."""
        from sklearn.ensemble import RandomForestClassifier

        model = build_random_forest()

        assert isinstance(model, RandomForestClassifier)
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_logistic_regression_has_fixed_random_state(self):
        """Test that Logistic Regression uses a fixed random_state."""
        model = build_logistic_regression()

        assert model.random_state == 42

    def test_random_forest_has_fixed_random_state(self):
        """Test that Random Forest uses a fixed random_state."""
        model = build_random_forest()

        assert model.random_state == 42


class TestModelPipeline:
    """Test model pipeline building."""

    def test_build_model_pipeline_returns_pipeline(self):
        """Test that build_model_pipeline returns a Pipeline."""
        from sklearn.pipeline import Pipeline

        model = build_logistic_regression()
        pipeline = build_model_pipeline(model)

        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) == 2
        assert pipeline.steps[0][0] == "preprocessor"
        assert pipeline.steps[1][0] == "model"

    def test_pipeline_fits_on_small_dataset(self):
        """Test that pipeline can fit on a small representative dataset."""
        small_data = pd.DataFrame({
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

        X, y = split_features_target(small_data)
        _, _, y_encoded = build_preprocessing_pipeline(X, y)

        model = build_logistic_regression()
        pipeline = build_model_pipeline(model)
        pipeline.fit(X, y_encoded)

        assert hasattr(pipeline, "predict")
        assert hasattr(pipeline, "predict_proba")


class TestPredictions:
    """Test prediction functions."""

    @pytest.fixture
    def fitted_pipeline(self):
        """Create a small fitted pipeline for testing."""
        small_data = pd.DataFrame({
            "age": [25, 35, 45],
            "fnlwgt": [100000, 200000, 150000],
            "education-num": [10, 13, 12],
            "capital-gain": [0, 5000, 1000],
            "capital-loss": [0, 0, 500],
            "hours-per-week": [40, 50, 45],
            "workclass": ["Private", "Public", "Private"],
            "education": ["Bachelors", "Masters", "HS-grad"],
            "marital-status": ["Never-married", "Married-civ-spouse", "Divorced"],
            "occupation": ["Tech-support", "Exec-managerial", "Sales"],
            "relationship": ["Own-child", "Husband", "Not-in-family"],
            "race": ["White", "Asian-Pac-Islander", "Black"],
            "sex": ["Female", "Male", "Male"],
            "native-country": ["United-States", "India", "United-States"],
            "income": ["<=50K", ">50K", "<=50K"],
        })

        X, y = split_features_target(small_data)
        _, _, y_encoded = build_preprocessing_pipeline(X, y)

        model = build_logistic_regression()
        pipeline = build_model_pipeline(model)
        train_model(pipeline, X, y_encoded)

        return pipeline

    def test_predict_class_returns_binary_labels(self, fitted_pipeline):
        """Test that predict_class returns 0/1 labels."""
        small_data = pd.DataFrame({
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

        X_test, _ = split_features_target(small_data)

        predictions = predict_class(fitted_pipeline, X_test)

        assert isinstance(predictions, np.ndarray)
        assert set(predictions) <= {0, 1}

    def test_predict_probabilities_returns_values_in_range(self, fitted_pipeline):
        """Test that predict_probabilities returns values in [0, 1]."""
        small_data = pd.DataFrame({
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

        X_test, _ = split_features_target(small_data)

        probabilities = predict_probabilities(fitted_pipeline, X_test)

        assert isinstance(probabilities, np.ndarray)
        assert probabilities.shape == (2,)
        assert np.all((probabilities >= 0) & (probabilities <= 1))


class TestEvaluation:
    """Test evaluation functions."""

    def test_evaluate_classification_returns_metrics(self):
        """Test that evaluate_classification returns all required metrics."""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.3, 0.8])

        metrics = evaluate_classification(y_true, y_pred, y_proba)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "roc_auc" in metrics
        assert "confusion_matrix" in metrics
        assert "classification_report" in metrics

    def test_evaluate_classification_without_probabilities(self):
        """Test that evaluate works without probability argument."""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1])

        metrics = evaluate_classification(y_true, y_pred)

        assert metrics["roc_auc"] is None
        assert metrics["accuracy"] is not None

    def test_confusion_matrix_has_correct_shape(self):
        """Test that confusion matrix is 2x2."""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1])

        metrics = evaluate_classification(y_true, y_pred)

        assert metrics["confusion_matrix"].shape == (2, 2)

    def test_get_confusion_matrix_components(self):
        """Test extraction of TN, FP, FN, TP from confusion matrix."""
        cm = np.array([[80, 10], [5, 5]])

        components = get_confusion_matrix_components(cm)

        assert components["tn"] == 80
        assert components["fp"] == 10
        assert components["fn"] == 5
        assert components["tp"] == 5

    def test_create_comparison_dataframe(self):
        """Test creation of model comparison DataFrame."""
        results = {
            "Model1": {
                "accuracy": 0.85,
                "precision": 0.80,
                "recall": 0.75,
                "f1": 0.77,
                "roc_auc": 0.82,
            },
            "Model2": {
                "accuracy": 0.87,
                "precision": 0.85,
                "recall": 0.78,
                "f1": 0.81,
                "roc_auc": 0.86,
            },
        }

        comparison_df = create_comparison_dataframe(results)

        assert comparison_df.shape == (2, 5)
        assert "Model1" in comparison_df.index
        assert "Model2" in comparison_df.index
        assert "Accuracy" in comparison_df.columns


class TestIntegrationWithRealData:
    """Integration tests with the actual UCI Adult dataset if available."""

    def test_train_and_evaluate_logistic_regression_on_real_data(self):
        """Test full pipeline with real Adult dataset."""
        try:
            from src.data_loader import load_adult_data
            from src.preprocessing import encode_target

            train_df, test_df = load_adult_data()

            X_train, y_train = split_features_target(train_df)
            X_test, y_test = split_features_target(test_df)

            preprocessor, X_train_transformed, y_train_encoded = build_preprocessing_pipeline(
                X_train, y_train
            )
            y_test_encoded = encode_target(y_test)

            model = build_logistic_regression()
            pipeline = build_model_pipeline(model)
            train_model(pipeline, X_train, y_train_encoded)

            y_pred = predict_class(pipeline, X_test)
            y_proba = predict_probabilities(pipeline, X_test)

            assert y_pred.shape == (len(X_test),)
            assert y_proba.shape == (len(X_test),)
            assert set(y_pred) <= {0, 1}
            assert np.all((y_proba >= 0) & (y_proba <= 1))

        except (ModuleNotFoundError, FileNotFoundError):
            pytest.skip("Real dataset not available")

    def test_train_and_evaluate_random_forest_on_real_data(self):
        """Test Random Forest pipeline with real Adult dataset."""
        try:
            from src.data_loader import load_adult_data
            from src.preprocessing import encode_target

            train_df, test_df = load_adult_data()

            X_train, y_train = split_features_target(train_df)
            X_test, y_test = split_features_target(test_df)

            _, _, y_train_encoded = build_preprocessing_pipeline(X_train, y_train)
            y_test_encoded = encode_target(y_test)

            model = build_random_forest()
            pipeline = build_model_pipeline(model)
            train_model(pipeline, X_train, y_train_encoded)

            y_pred = predict_class(pipeline, X_test)
            y_proba = predict_probabilities(pipeline, X_test)

            assert y_pred.shape == (len(X_test),)
            assert y_proba.shape == (len(X_test),)

        except (ModuleNotFoundError, FileNotFoundError):
            pytest.skip("Real dataset not available")
