"""Evaluation utilities for classification metrics and validation reporting.

This module provides reusable evaluation functions for binary classification models.

Functions calculate:
- Accuracy, precision, recall, F1-score
- ROC-AUC
- Confusion matrix
- Classification report with target names
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET_NAMES = ["<=50K", ">50K"]


def evaluate_classification(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute classification metrics for a binary classification task.
    
    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        True binary labels (0 or 1).
    y_pred : np.ndarray
        Predicted class labels (0 or 1).
    y_proba : np.ndarray, optional
        Predicted probabilities for the positive class.
        If provided, ROC-AUC is computed.
    
    Returns
    -------
    dict[str, Any]
        Dictionary containing metrics:
        - accuracy
        - precision
        - recall
        - f1
        - roc_auc (if y_proba is provided)
        - confusion_matrix
        - classification_report
    """
    if isinstance(y_true, pd.Series):
        y_true = y_true.values
    
    results: dict[str, Any] = {}
    
    results["accuracy"] = float(accuracy_score(y_true, y_pred))
    results["precision"] = float(precision_score(y_true, y_pred))
    results["recall"] = float(recall_score(y_true, y_pred))
    results["f1"] = float(f1_score(y_true, y_pred))
    
    if y_proba is not None:
        results["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        results["roc_auc"] = None
    
    cm = confusion_matrix(y_true, y_pred)
    results["confusion_matrix"] = cm
    
    report = classification_report(
        y_true,
        y_pred,
        target_names=TARGET_NAMES,
        output_dict=False,
    )
    results["classification_report"] = report
    
    return results


def print_metrics(metrics: dict[str, Any], model_name: str) -> None:
    """Pretty-print classification metrics.
    
    Parameters
    ----------
    metrics : dict[str, Any]
        Metrics dictionary from evaluate_classification.
    model_name : str
        Name of the model for display.
    """
    print(f"\n=== {model_name.upper()} ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print()
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    
    print()
    print("Classification Report:")
    print(metrics["classification_report"])


def create_comparison_dataframe(
    models_results: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Create a comparison DataFrame for multiple models.
    
    Parameters
    ----------
    models_results : dict[str, dict[str, Any]]
        Dictionary mapping model names to their metrics dictionaries.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with models as rows and metrics as columns.
    """
    comparison_data = {}
    
    for model_name, metrics in models_results.items():
        comparison_data[model_name] = {
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1"],
            "ROC-AUC": metrics.get("roc_auc"),
        }
    
    return pd.DataFrame(comparison_data).T


def get_confusion_matrix_components(
    cm: np.ndarray,
) -> dict[str, int]:
    """Extract TN, FP, FN, TP from a 2x2 confusion matrix.
    
    Confusion matrix layout:
    [[TN, FP],
     [FN, TP]]
    
    Parameters
    ----------
    cm : np.ndarray
        2x2 confusion matrix.
    
    Returns
    -------
    dict[str, int]
        Dictionary with keys: tn, fp, fn, tp
    """
    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix; got {cm.shape}.")
    
    return {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
