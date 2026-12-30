"""
Fairness and bias assessment utilities.

This module provides group-based fairness metrics for evaluating
classification performance across sensitive attributes such as
sex and race.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _validate_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    """Validate that required columns exist."""
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )


def _safe_divide(
    numerator: float,
    denominator: float,
) -> float:
    """Safely divide two numbers."""
    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


def calculate_group_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive_attribute: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """
    Calculate classification and fairness-related metrics by group.

    Metrics:
    - sample_count
    - positive_rate
    - true_positive_rate
    - false_positive_rate
    - precision
    - recall

    Parameters
    ----------
    y_true : array-like
        True binary labels where 1 represents >50K.

    y_pred : array-like
        Predicted binary labels.

    sensitive_attribute : array-like
        Sensitive group membership, such as sex or race.

    Returns
    -------
    pandas.DataFrame
        One row per group.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sensitive_attribute = np.asarray(sensitive_attribute)

    if not (
        len(y_true)
        == len(y_pred)
        == len(sensitive_attribute)
    ):
        raise ValueError(
            "y_true, y_pred, and sensitive_attribute "
            "must have the same length."
        )

    rows: list[dict[str, Any]] = []

    for group in pd.unique(sensitive_attribute):

        mask = sensitive_attribute == group

        group_true = y_true[mask]
        group_pred = y_pred[mask]

        tp = int(
            np.sum(
                (group_true == 1)
                & (group_pred == 1)
            )
        )

        tn = int(
            np.sum(
                (group_true == 0)
                & (group_pred == 0)
            )
        )

        fp = int(
            np.sum(
                (group_true == 0)
                & (group_pred == 1)
            )
        )

        fn = int(
            np.sum(
                (group_true == 1)
                & (group_pred == 0)
            )
        )

        positive_predictions = int(
            np.sum(group_pred == 1)
        )

        rows.append(
            {
                "group": str(group),
                "sample_count": int(len(group_true)),
                "positive_rate": _safe_divide(
                    positive_predictions,
                    len(group_true),
                ),
                "true_positive_rate": _safe_divide(
                    tp,
                    tp + fn,
                ),
                "false_positive_rate": _safe_divide(
                    fp,
                    fp + tn,
                ),
                "precision": _safe_divide(
                    tp,
                    tp + fp,
                ),
                "recall": _safe_divide(
                    tp,
                    tp + fn,
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_fairness_differences(
    group_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate maximum and minimum group differences.

    The differences are calculated relative to the best and worst
    observed groups for each metric.

    Parameters
    ----------
    group_metrics : pandas.DataFrame
        Output from calculate_group_metrics().

    Returns
    -------
    pandas.DataFrame
        Fairness comparison table.
    """

    metric_columns = [
        "positive_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision",
        "recall",
    ]

    rows: list[dict[str, Any]] = []

    for metric in metric_columns:

        valid = group_metrics[
            ["group", metric]
        ].dropna()

        if valid.empty:
            continue

        max_row = valid.loc[
            valid[metric].idxmax()
        ]

        min_row = valid.loc[
            valid[metric].idxmin()
        ]

        difference = float(
            max_row[metric] - min_row[metric]
        )

        rows.append(
            {
                "metric": metric,
                "best_group": str(max_row["group"]),
                "best_value": float(max_row[metric]),
                "worst_group": str(min_row["group"]),
                "worst_value": float(min_row[metric]),
                "absolute_difference": difference,
            }
        )

    return pd.DataFrame(rows)


def calculate_demographic_parity_ratio(
    group_metrics: pd.DataFrame,
) -> float:
    """
    Calculate the demographic parity ratio.

    This is:

        minimum positive prediction rate
        --------------------------------
        maximum positive prediction rate

    A value closer to 1 indicates more similar positive prediction
    rates between groups.

    Parameters
    ----------
    group_metrics : pandas.DataFrame
        Output from calculate_group_metrics().

    Returns
    -------
    float
        Demographic parity ratio.
    """

    rates = group_metrics["positive_rate"].dropna()

    if rates.empty:
        return np.nan

    maximum = rates.max()

    if maximum == 0:
        return np.nan

    return float(rates.min() / maximum)


def calculate_equal_opportunity_difference(
    group_metrics: pd.DataFrame,
) -> float:
    """
    Calculate equal opportunity difference.

    This is the difference between the highest and lowest
    group true-positive rates.

    Smaller values indicate more similar true-positive rates.
    """

    rates = group_metrics["true_positive_rate"].dropna()

    if rates.empty:
        return np.nan

    return float(rates.max() - rates.min())


def evaluate_sensitive_attribute(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive_attribute: pd.Series | np.ndarray,
    attribute_name: str,
) -> dict[str, Any]:
    """
    Perform a complete fairness analysis for one sensitive attribute.

    Parameters
    ----------
    y_true : array-like
        True binary labels.

    y_pred : array-like
        Predicted binary labels.

    sensitive_attribute : array-like
        Group membership values.

    attribute_name : str
        Name of the sensitive attribute.

    Returns
    -------
    dict
        Complete group metrics and fairness statistics.
    """

    group_metrics = calculate_group_metrics(
        y_true,
        y_pred,
        sensitive_attribute,
    )

    differences = calculate_fairness_differences(
        group_metrics
    )

    demographic_parity_ratio = (
        calculate_demographic_parity_ratio(
            group_metrics
        )
    )

    equal_opportunity_difference = (
        calculate_equal_opportunity_difference(
            group_metrics
        )
    )

    return {
        "attribute": attribute_name,

        "group_metrics": {
            row["group"]: {
                "sample_count": int(
                    row["sample_count"]
                ),
                "positive_rate": float(
                    row["positive_rate"]
                ),
                "true_positive_rate": float(
                    row["true_positive_rate"]
                ),
                "false_positive_rate": float(
                    row["false_positive_rate"]
                ),
                "precision": float(
                    row["precision"]
                ),
                "recall": float(
                    row["recall"]
                ),
            }
            for _, row in group_metrics.iterrows()
        },

        "fairness_differences": {
            row["metric"]: {
                "best_group": str(
                    row["best_group"]
                ),
                "best_value": float(
                    row["best_value"]
                ),
                "worst_group": str(
                    row["worst_group"]
                ),
                "worst_value": float(
                    row["worst_value"]
                ),
                "difference": float(
                    row["absolute_difference"]
                ),
            }
            for _, row in differences.iterrows()
        },

        "demographic_parity_ratio": (
            demographic_parity_ratio
        ),

        "equal_opportunity_difference": (
            equal_opportunity_difference
        ),
    }