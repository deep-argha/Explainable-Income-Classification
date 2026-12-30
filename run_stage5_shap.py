#!/usr/bin/env python
"""
Stage 5 SHAP Explainability Experiment.

This script:
1. Loads the official train/test split
2. Builds and trains the Random Forest model from Stage 4
3. Computes SHAP values using TreeExplainer
4. Creates global feature importance explanations
5. Creates local explanations for selected instances
6. Generates report-ready visualizations
7. Saves results to reports/ and figures/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data_loader import load_adult_data
from src.explainability import (
    build_tree_explainer,
    compute_shap_values,
    create_shap_explanation,
    explain_single_prediction,
    get_class_one_base_value,
    get_global_feature_importance,
    get_top_features,
    transform_for_explanation,
)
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
    get_feature_names,
    split_features_target,
)


def main():
    """Run the full Stage 5 SHAP explainability experiment."""

    print("=" * 80)
    print("STAGE 5: SHAP EXPLAINABILITY")
    print("=" * 80)

    reports_dir = Path("reports")
    figures_dir = Path("figures")

    reports_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    print("\n[1/8] Loading Adult dataset...")

    train_df, test_df = load_adult_data()

    print(f"  Train: {train_df.shape}")
    print(f"  Test: {test_df.shape}")

    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    # ------------------------------------------------------------------
    # 2. Preprocessing
    # ------------------------------------------------------------------
    print("\n[2/8] Building preprocessing pipeline...")

    preprocessor, X_train_transformed, y_train_encoded = (
        build_preprocessing_pipeline(
            X_train,
            y_train,
        )
    )

    X_test_transformed = preprocessor.transform(X_test)
    y_test_encoded = encode_target(y_test)

    feature_names = get_feature_names(preprocessor)

    print(f"  Transformed features: {len(feature_names)}")

    # ------------------------------------------------------------------
    # 3. Train Random Forest
    # ------------------------------------------------------------------
    print("\n[3/8] Training Random Forest model...")

    model = build_random_forest()
    pipeline = build_model_pipeline(model)

    train_model(
        pipeline,
        X_train,
        y_train_encoded,
    )

    print("  ✓ Model trained")

    # ------------------------------------------------------------------
    # 4. Compute SHAP values
    # ------------------------------------------------------------------
    print("\n[4/8] Computing SHAP values...")

    # Use a deterministic subset of the test set so the experiment
    # remains practical on a CPU-based environment.
    X_test_sample = X_test.iloc[:100].copy()

    X_test_sample_transformed = transform_for_explanation(
        pipeline,
        X_test_sample,
    )

    explainer = build_tree_explainer(pipeline)

    # Get the actual expected/base value for class 1 (>50K).
    base_value = get_class_one_base_value(explainer)

    shap_values = compute_shap_values(
        explainer,
        X_test_sample_transformed,
    )

    print(f"  SHAP values computed: {shap_values.shape}")
    print(f"  Class-1 base value: {base_value:.6f}")

    # Create the main SHAP Explanation object using the correct
    # TreeExplainer expected value rather than zero.
    explanation = create_shap_explanation(
        shap_values,
        X_test_sample_transformed,
        feature_names,
        base_value,
    )

    # ------------------------------------------------------------------
    # 5. Global feature importance
    # ------------------------------------------------------------------
    print("\n[5/8] Computing global feature importance...")

    importance_df = get_global_feature_importance(
        shap_values,
        feature_names,
    )

    top_15 = get_top_features(
        importance_df,
        n=15,
    )

    print("\n  Top 15 features by mean absolute SHAP:")
    print("  " + "-" * 60)

    for idx, row in top_15.iterrows():
        print(
            f"  {row['feature']:<40}"
            f"{row['mean_abs_shap']:>10.6f}"
        )

    # ------------------------------------------------------------------
    # 6. Global SHAP visualizations
    # ------------------------------------------------------------------
    print("\n[6/8] Creating global SHAP visualizations...")

    # ---- Global bar chart ----
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        range(len(top_15)),
        top_15["mean_abs_shap"].values,
    )

    ax.set_yticks(range(len(top_15)))
    ax.set_yticklabels(top_15["feature"].values)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean |SHAP value| "
        "(average impact on model output)",
        fontsize=11,
    )

    ax.set_title(
        "Top 15 Features by Mean Absolute SHAP Value",
        fontsize=12,
        fontweight="bold",
    )

    ax.grid(
        True,
        alpha=0.3,
        axis="x",
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir / "shap_global_bar.png",
        dpi=150,
        bbox_inches="tight",
    )

    print("  ✓ Saved: figures/shap_global_bar.png")

    plt.close()

    # ---- SHAP beeswarm-style visualization ----
    fig, ax = plt.subplots(figsize=(12, 7))

    top_15_features = top_15["feature"].values

    top_15_indices = [
        feature_names.index(feature)
        for feature in top_15_features
    ]

    top_15_shap = shap_values[:, top_15_indices]

    rng = np.random.default_rng(42)

    for i in range(len(top_15_features)):
        y_pos = rng.normal(
            i,
            0.04,
            size=len(top_15_shap),
        )

        ax.scatter(
            top_15_shap[:, i],
            y_pos,
            alpha=0.4,
            s=18,
        )

    ax.axvline(
        0,
        linewidth=1,
        linestyle="--",
    )

    ax.set_yticks(range(len(top_15_features)))
    ax.set_yticklabels(top_15_features)
    ax.invert_yaxis()

    ax.set_xlabel(
        "SHAP value (impact on model output)",
        fontsize=11,
    )

    ax.set_title(
        "SHAP Beeswarm Plot - Top 15 Features",
        fontsize=12,
        fontweight="bold",
    )

    ax.grid(
        True,
        alpha=0.3,
        axis="x",
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir / "shap_beeswarm.png",
        dpi=150,
        bbox_inches="tight",
    )

    print("  ✓ Saved: figures/shap_beeswarm.png")

    plt.close()

    # ------------------------------------------------------------------
    # 7. Local SHAP explanations
    # ------------------------------------------------------------------
    print("\n[7/8] Creating local SHAP explanations...")

    # IMPORTANT:
    # Local examples are selected only from the same 500 test records
    # for which SHAP values were calculated.
    y_test_sample = (
        y_test_encoded.iloc[:len(X_test_sample)]
        .to_numpy()
    )

    y_pred_sample = predict_class(
        pipeline,
        X_test_sample,
    )

    y_proba_sample = predict_probabilities(
        pipeline,
        X_test_sample,
    )

    # Find correctly classified low-income examples.
    low_income_candidates = np.where(
        (y_test_sample == 0)
        & (y_pred_sample == 0)
    )[0]

    # Find correctly classified high-income examples.
    high_income_candidates = np.where(
        (y_test_sample == 1)
        & (y_pred_sample == 1)
    )[0]

    # Fallback to any predicted example if no correct example exists.
    example_low = (
        int(low_income_candidates[0])
        if len(low_income_candidates) > 0
        else int(np.where(y_pred_sample == 0)[0][0])
    )

    example_high = (
        int(high_income_candidates[0])
        if len(high_income_candidates) > 0
        else int(np.where(y_pred_sample == 1)[0][0])
    )

    print(
        f"  Local example 1 (<=50K): "
        f"index {example_low}"
    )

    print(
        f"    True label: "
        f"{y_test_sample[example_low]}"
    )

    print(
        f"    Predicted: "
        f"{y_pred_sample[example_low]}"
    )

    print(
        f"    Probability >50K: "
        f"{y_proba_sample[example_low]:.4f}"
    )

    print(
        f"  Local example 2 (>50K): "
        f"index {example_high}"
    )

    print(
        f"    True label: "
        f"{y_test_sample[example_high]}"
    )

    print(
        f"    Predicted: "
        f"{y_pred_sample[example_high]}"
    )

    print(
        f"    Probability >50K: "
        f"{y_proba_sample[example_high]:.4f}"
    )

    # ---- Local explanation: <=50K ----
    if example_low < len(shap_values):

        local_exp_low = explain_single_prediction(
            shap_values=shap_values,
            X_transformed=X_test_sample_transformed,
            feature_names=feature_names,
            index=example_low,
            base_value=base_value,
        )

        shap.plots.waterfall(
            local_exp_low,
            max_display=10,
            show=False,
        )

        plt.title(
            f"SHAP Local Explanation - "
            f"Example {example_low} "
            f"(Predicted <=50K)",
            fontsize=12,
            fontweight="bold",
        )

        plt.tight_layout()

        plt.savefig(
            figures_dir / "shap_local_low_income.png",
            dpi=150,
            bbox_inches="tight",
        )

        print(
            "  ✓ Saved: "
            "figures/shap_local_low_income.png"
        )

        plt.close()

    # ---- Local explanation: >50K ----
    if example_high < len(shap_values):

        local_exp_high = explain_single_prediction(
            shap_values=shap_values,
            X_transformed=X_test_sample_transformed,
            feature_names=feature_names,
            index=example_high,
            base_value=base_value,
        )

        shap.plots.waterfall(
            local_exp_high,
            max_display=10,
            show=False,
        )

        plt.title(
            f"SHAP Local Explanation - "
            f"Example {example_high} "
            f"(Predicted >50K)",
            fontsize=12,
            fontweight="bold",
        )

        plt.tight_layout()

        plt.savefig(
            figures_dir / "shap_local_high_income.png",
            dpi=150,
            bbox_inches="tight",
        )

        print(
            "  ✓ Saved: "
            "figures/shap_local_high_income.png"
        )

        plt.close()

    # ------------------------------------------------------------------
    # 8. Save results
    # ------------------------------------------------------------------
    print("\n[8/8] Saving results...")

    importance_df.to_csv(
        reports_dir / "shap_global_importance.csv",
        index=False,
    )

    print(
        "  ✓ Saved: "
        "reports/shap_global_importance.csv"
    )

    summary_data = {
        "stage": 5,
        "model": "RandomForestClassifier",
        "n_trees": 300,
        "training_samples": len(X_train_transformed),
        "test_samples": len(y_test_encoded),
        "shap_samples": len(shap_values),
        "transformed_features": len(feature_names),
        "class_one_base_value": float(base_value),
        "top_15_features": (
            top_15[
                ["feature", "mean_abs_shap"]
            ].to_dict(
                orient="records"
            )
        ),
        "local_example_low_income": {
            "index": int(example_low),
            "true_label": int(
                y_test_sample[example_low]
            ),
            "predicted_label": int(
                y_pred_sample[example_low]
            ),
            "probability_high_income": float(
                y_proba_sample[example_low]
            ),
        },
        "local_example_high_income": {
            "index": int(example_high),
            "true_label": int(
                y_test_sample[example_high]
            ),
            "predicted_label": int(
                y_pred_sample[example_high]
            ),
            "probability_high_income": float(
                y_proba_sample[example_high]
            ),
        },
    }

    with open(
        reports_dir / "shap_summary.json",
        "w",
    ) as f:
        json.dump(
            summary_data,
            f,
            indent=2,
        )

    print(
        "  ✓ Saved: "
        "reports/shap_summary.json"
    )

    # ------------------------------------------------------------------
    # Final results
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE 5 RESULTS")
    print("=" * 80)

    print("\nDataset Summary:")

    print(
        f"  Training samples: "
        f"{len(X_train_transformed)}"
    )

    print(
        f"  Test samples: "
        f"{len(y_test_encoded)}"
    )

    print(
        f"  SHAP samples: "
        f"{len(shap_values)}"
    )

    print(
        f"  Transformed features: "
        f"{len(feature_names)}"
    )

    print(
        f"  Class-1 base value: "
        f"{base_value:.6f}"
    )

    print("\nModel:")

    print(
        "  Algorithm: "
        "Random Forest Classifier"
    )

    print(
        "  Trees: 300"
    )

    print("\nTop 5 Features by Mean Absolute SHAP:")

    for idx, row in top_15.head(5).iterrows():
        print(
            f"  {idx + 1}. "
            f"{row['feature']:<38} "
            f"{row['mean_abs_shap']:>10.6f}"
        )

    print("\nLocal Example 1 (<=50K):")

    print(
        f"  Index: {example_low}"
    )

    print(
        f"  True: {y_test_sample[example_low]} "
        f"| Pred: {y_pred_sample[example_low]} "
        f"| Prob: {y_proba_sample[example_low]:.4f}"
    )

    print("\nLocal Example 2 (>50K):")

    print(
        f"  Index: {example_high}"
    )

    print(
        f"  True: {y_test_sample[example_high]} "
        f"| Pred: {y_pred_sample[example_high]} "
        f"| Prob: {y_proba_sample[example_high]:.4f}"
    )

    print("\nGenerated Outputs:")

    print(
        "  figures/shap_global_bar.png"
    )

    print(
        "  figures/shap_beeswarm.png"
    )

    print(
        "  figures/shap_local_low_income.png"
    )

    print(
        "  figures/shap_local_high_income.png"
    )

    print(
        "  reports/shap_global_importance.csv"
    )

    print(
        "  reports/shap_summary.json"
    )

    print("\n" + "=" * 80)
    print("STAGE 5 COMPLETE")
    print("=" * 80)

    return summary_data


if __name__ == "__main__":
    results = main()