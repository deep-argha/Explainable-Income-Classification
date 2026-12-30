#!/usr/bin/env python
"""
Stage 6: Fairness and Ethical Analysis

This script:
1. Loads the official Adult train/test split.
2. Builds the same preprocessing pipeline used in previous stages.
3. Trains the Random Forest model.
4. Generates predictions on the complete official test set.
5. Evaluates model behavior across sensitive attributes:
   - sex
   - race
6. Calculates group-level performance and fairness metrics.
7. Saves CSV and JSON reports.
8. Generates a report-ready fairness comparison figure.

Important:
- The official test set is used only for final evaluation.
- No fairness metric is used to train or tune the model.
- Fairness metrics describe model behavior and do not establish causality.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_adult_data
from src.fairness import evaluate_sensitive_attribute
from src.models import (
    build_model_pipeline,
    build_random_forest,
    predict_class,
    predict_probabilities,
    train_model,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    encode_target,
    split_features_target,
)


def make_json_serializable(obj):
    """Convert NumPy/Pandas values into JSON-compatible Python values."""

    if isinstance(obj, dict):
        return {
            str(key): make_json_serializable(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(value) for value in obj]

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if pd.isna(obj):
        return None

    return obj


def group_metrics_to_dataframe(result):
    """Convert fairness group metrics into a DataFrame."""

    group_metrics = result["group_metrics"]

    rows = []

    for group_name, metrics in group_metrics.items():
        row = {
            "group": group_name,
            **metrics,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def create_fairness_figure(sex_df, race_df, figures_dir):
    """Create a report-ready comparison of key fairness metrics."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --------------------------------------------------------------
    # Sex - Positive Prediction Rate
    # --------------------------------------------------------------
    axes[0, 0].bar(
        sex_df["group"].astype(str),
        sex_df["positive_rate"],
    )
    axes[0, 0].set_title("Positive Prediction Rate by Sex")
    axes[0, 0].set_ylabel("Rate")
    axes[0, 0].set_xlabel("Sex")
    axes[0, 0].tick_params(axis="x", rotation=20)

    # --------------------------------------------------------------
    # Sex - True Positive Rate
    # --------------------------------------------------------------
    axes[0, 1].bar(
        sex_df["group"].astype(str),
        sex_df["true_positive_rate"],
    )
    axes[0, 1].set_title("True Positive Rate by Sex")
    axes[0, 1].set_ylabel("TPR")
    axes[0, 1].set_xlabel("Sex")
    axes[0, 1].tick_params(axis="x", rotation=20)

    # --------------------------------------------------------------
    # Race - Positive Prediction Rate
    # --------------------------------------------------------------
    axes[1, 0].bar(
        race_df["group"].astype(str),
        race_df["positive_rate"],
    )
    axes[1, 0].set_title("Positive Prediction Rate by Race")
    axes[1, 0].set_ylabel("Rate")
    axes[1, 0].set_xlabel("Race")
    axes[1, 0].tick_params(axis="x", rotation=35)

    # --------------------------------------------------------------
    # Race - True Positive Rate
    # --------------------------------------------------------------
    axes[1, 1].bar(
        race_df["group"].astype(str),
        race_df["true_positive_rate"],
    )
    axes[1, 1].set_title("True Positive Rate by Race")
    axes[1, 1].set_ylabel("TPR")
    axes[1, 1].set_xlabel("Race")
    axes[1, 1].tick_params(axis="x", rotation=35)

    fig.suptitle(
        "Fairness Analysis of Random Forest Predictions",
        fontsize=16,
    )

    plt.tight_layout()

    output_path = figures_dir / "fairness_comparison.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


def print_fairness_result(result):
    """Print a readable fairness summary."""

    attribute = result["attribute"]

    print("\n" + "-" * 80)
    print(f"FAIRNESS ANALYSIS: {attribute.upper()}")
    print("-" * 80)

    print("\nGroup Metrics:")

    for group, metrics in result["group_metrics"].items():

        print(f"\n  Group: {group}")

        print(
            f"    Samples:              "
            f"{metrics['sample_count']}"
        )

        print(
            f"    Positive prediction:  "
            f"{metrics['positive_rate']:.4f}"
        )

        print(
            f"    True positive rate:   "
            f"{metrics['true_positive_rate']:.4f}"
        )

        print(
            f"    False positive rate:  "
            f"{metrics['false_positive_rate']:.4f}"
        )

        print(
            f"    Precision:            "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"    Recall:               "
            f"{metrics['recall']:.4f}"
        )

    print("\nFairness Differences:")

    differences = result["fairness_differences"]

    for metric, values in differences.items():

        print(
            f"  {metric}: "
            f"{values['difference']:.4f} "
            f"(best: {values['best_group']}, "
            f"worst: {values['worst_group']})"
        )

    print(
        "\n  Demographic Parity Ratio: "
        f"{result['demographic_parity_ratio']:.4f}"
    )

    print(
        "  Equal Opportunity Difference: "
        f"{result['equal_opportunity_difference']:.4f}"
    )


def main():
    """Run the complete Stage 6 fairness analysis."""

    print("=" * 80)
    print("STAGE 6: FAIRNESS & ETHICAL ANALYSIS")
    print("=" * 80)

    reports_dir = Path("reports")
    figures_dir = Path("figures")

    reports_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------

    print("\n[1/7] Loading Adult dataset...")

    train_df, test_df = load_adult_data()

    print(f"  Train: {train_df.shape}")
    print(f"  Test:  {test_df.shape}")

    # ------------------------------------------------------------------
    # 2. Prepare features and preprocessing
    # ------------------------------------------------------------------

    print("\n[2/7] Building preprocessing pipeline...")

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    preprocessor, X_train_transformed, y_train_encoded = (
        build_preprocessing_pipeline(
            X_train,
            y_train,
        )
    )

    # Transform test data using the already-fitted training preprocessor.
    X_test_transformed = preprocessor.transform(X_test)
    y_test_encoded = encode_target(y_test)

    print(
        f"  Training samples: {X_train_transformed.shape[0]}"
    )

    print(
        f"  Test samples:     {X_test_transformed.shape[0]}"
    )

    print(
        f"  Transformed features: "
        f"{X_train_transformed.shape[1]}"
    )

    # ------------------------------------------------------------------
    # 3. Train Random Forest
    # ------------------------------------------------------------------

    print("\n[3/7] Training Random Forest model...")

    model = build_random_forest()
    pipeline = build_model_pipeline(model)

    train_model(
        pipeline,
        X_train,
        y_train_encoded,
    )

    print("  ✓ Random Forest trained")

    # ------------------------------------------------------------------
    # 4. Generate predictions on complete test set
    # ------------------------------------------------------------------

    print("\n[4/7] Generating predictions on full test set...")

    y_pred = predict_class(
        pipeline,
        X_test,
    )

    y_proba = predict_probabilities(
        pipeline,
        X_test,
    )

    print(
        f"  Predictions generated: {len(y_pred)}"
    )

    print(
        f"  Mean predicted >50K probability: "
        f"{np.mean(y_proba):.4f}"
    )

    # ------------------------------------------------------------------
    # 5. Fairness analysis
    # ------------------------------------------------------------------

    print("\n[5/7] Evaluating fairness across sensitive attributes...")

    # Important:
    # Use the ORIGINAL, unencoded test columns for fairness analysis.
    # This keeps the group labels interpretable.
    sex_result = evaluate_sensitive_attribute(
    y_test_encoded,
    y_pred,
    X_test["sex"],
    "sex",
)

    race_result = evaluate_sensitive_attribute(
    y_test_encoded,
    y_pred,
    X_test["race"],
    "race",
)

    print_fairness_result(sex_result)
    print_fairness_result(race_result)

    # ------------------------------------------------------------------
    # 6. Save detailed reports
    # ------------------------------------------------------------------

    print("\n[6/7] Saving fairness reports...")

    sex_df = group_metrics_to_dataframe(sex_result)
    race_df = group_metrics_to_dataframe(race_result)

    sex_csv = reports_dir / "fairness_sex.csv"
    race_csv = reports_dir / "fairness_race.csv"

    sex_df.to_csv(
        sex_csv,
        index=False,
    )

    race_df.to_csv(
        race_csv,
        index=False,
    )

    print(f"  ✓ Saved: {sex_csv}")
    print(f"  ✓ Saved: {race_csv}")

    fairness_summary = {
        "stage": 6,
        "model": "RandomForestClassifier",
        "training_samples": int(len(y_train_encoded)),
        "test_samples": int(len(y_test_encoded)),
        "sensitive_attributes": {
            "sex": sex_result,
            "race": race_result,
        },
        "interpretation_note": (
            "Fairness metrics describe differences in model "
            "behavior across observed groups. They do not "
            "establish causal relationships or prove that the "
            "model caused the observed socioeconomic differences."
        ),
    }

    fairness_summary = make_json_serializable(
        fairness_summary
    )

    json_path = reports_dir / "fairness_summary.json"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            fairness_summary,
            file,
            indent=2,
        )

    print(f"  ✓ Saved: {json_path}")

    # ------------------------------------------------------------------
    # 7. Create visualization
    # ------------------------------------------------------------------

    print("\n[7/7] Creating fairness visualization...")

    figure_path = create_fairness_figure(
        sex_df,
        race_df,
        figures_dir,
    )

    print(f"  ✓ Saved: {figure_path}")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("STAGE 6 RESULTS")
    print("=" * 80)

    print("\nDataset:")
    print(f"  Training samples: {len(y_train_encoded)}")
    print(f"  Test samples:     {len(y_test_encoded)}")

    print("\nModel:")
    print("  Random Forest Classifier")
    print("  Evaluation performed on complete official test set")

    print("\nFairness:")
    print(
        f"  Sex — Demographic Parity Ratio: "
        f"{sex_result['demographic_parity_ratio']:.4f}"
    )

    print(
        f"  Sex — Equal Opportunity Difference: "
        f"{sex_result['equal_opportunity_difference']:.4f}"
    )

    print(
        f"  Race — Demographic Parity Ratio: "
        f"{race_result['demographic_parity_ratio']:.4f}"
    )

    print(
        f"  Race — Equal Opportunity Difference: "
        f"{race_result['equal_opportunity_difference']:.4f}"
    )

    print("\nGenerated Outputs:")
    print("  reports/fairness_sex.csv")
    print("  reports/fairness_race.csv")
    print("  reports/fairness_summary.json")
    print("  figures/fairness_comparison.png")

    print("\n" + "=" * 80)
    print("STAGE 6 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()