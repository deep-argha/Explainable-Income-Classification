#!/usr/bin/env python
"""Stage 4 Real Data Experiment: Train and evaluate models on Adult Income dataset.

This script:
1. Loads the official train/test split
2. Builds Logistic Regression and Random Forest pipelines
3. Trains both models ONLY on training data
4. Evaluates ONLY on test data
5. Creates visualizations (confusion matrices, ROC curves)
6. Produces model comparison results
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc

from src.data_loader import load_adult_data
from src.preprocessing import (
    split_features_target,
    build_preprocessing_pipeline,
    encode_target,
    get_feature_names,
)
from src.models import (
    build_logistic_regression,
    build_random_forest,
    build_model_pipeline,
    train_model,
    predict_class,
    predict_probabilities,
)
from src.evaluation import (
    evaluate_classification,
    print_metrics,
    create_comparison_dataframe,
)


def main():
    """Run the full Stage 4 real-data experiment."""
    
    print("=" * 80)
    print("STAGE 4: MODEL TRAINING AND EVALUATION")
    print("=" * 80)
    
    print("\n[1/6] Loading Adult dataset...")
    train_df, test_df = load_adult_data()
    print(f"  Train shape: {train_df.shape}")
    print(f"  Test shape: {test_df.shape}")
    
    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)
    
    print(f"  Train features: {X_train.shape}")
    print(f"  Test features: {X_test.shape}")
    
    print("\n[2/6] Building preprocessing pipeline...")
    preprocessor, X_train_transformed, y_train_encoded = build_preprocessing_pipeline(
        X_train, y_train
    )
    X_test_transformed = preprocessor.transform(X_test)
    y_test_encoded = encode_target(y_test)
    
    feature_names = get_feature_names(preprocessor)
    print(f"  Transformed features: {len(feature_names)}")
    print(f"  First 10 feature names: {feature_names[:10]}")
    
    print("\n[3/6] Training Logistic Regression and Random Forest...")
    lr_model = build_logistic_regression()
    lr_pipeline = build_model_pipeline(lr_model)
    train_model(lr_pipeline, X_train, y_train_encoded)
    print("  ✓ Logistic Regression trained")
    
    rf_model = build_random_forest()
    rf_pipeline = build_model_pipeline(rf_model)
    train_model(rf_pipeline, X_train, y_train_encoded)
    print("  ✓ Random Forest trained")
    
    print("\n[4/6] Evaluating on test data...")
    y_pred_lr = predict_class(lr_pipeline, X_test)
    y_proba_lr = predict_probabilities(lr_pipeline, X_test)
    metrics_lr = evaluate_classification(y_test_encoded, y_pred_lr, y_proba_lr)
    
    y_pred_rf = predict_class(rf_pipeline, X_test)
    y_proba_rf = predict_probabilities(rf_pipeline, X_test)
    metrics_rf = evaluate_classification(y_test_encoded, y_pred_rf, y_proba_rf)
    print("  ✓ Evaluation complete")
    
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE RESULTS")
    print("=" * 80)
    
    print_metrics(metrics_lr, "Logistic Regression")
    print_metrics(metrics_rf, "Random Forest")
    
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    comparison_df = create_comparison_dataframe({
        "Logistic Regression": metrics_lr,
        "Random Forest": metrics_rf,
    })
    print(comparison_df.to_string())
    
    print("\n[5/6] Creating visualizations...")
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)
    
    sns.set_style("whitegrid")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    sns.heatmap(
        metrics_lr["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0],
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"],
        cbar_kws={"label": "Count"},
    )
    axes[0].set_title("Logistic Regression Confusion Matrix")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")
    
    sns.heatmap(
        metrics_rf["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Greens",
        ax=axes[1],
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"],
        cbar_kws={"label": "Count"},
    )
    axes[1].set_title("Random Forest Confusion Matrix")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")
    
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    print("  ✓ Saved: figures/confusion_matrices.png")
    plt.close()
    
    fpr_lr, tpr_lr, _ = roc_curve(y_test_encoded, y_proba_lr)
    roc_auc_lr = auc(fpr_lr, tpr_lr)
    
    fpr_rf, tpr_rf, _ = roc_curve(y_test_encoded, y_proba_rf)
    roc_auc_rf = auc(fpr_rf, tpr_rf)
    
    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr_lr,
        tpr_lr,
        label=f"Logistic Regression (AUC = {roc_auc_lr:.4f})",
        linewidth=2,
    )
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_rf:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", label="Random", linewidth=1)
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("ROC Curves - Model Comparison", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curves.png", dpi=150, bbox_inches="tight")
    print("  ✓ Saved: figures/roc_curves.png")
    plt.close()
    
    print("\n[6/6] Generating summary...")
    
    print("\n" + "=" * 80)
    print("DATASET SUMMARY")
    print("=" * 80)
    print(f"Training set size: {len(y_train_encoded)} samples")
    print(f"Test set size: {len(y_test_encoded)} samples")
    print(f"Total samples: {len(y_train_encoded) + len(y_test_encoded)}")
    print(f"\nTest set class distribution:")
    print(f"  Negative class (<=50K): {(y_test_encoded == 0).sum()} samples ({100*(y_test_encoded == 0).sum()/len(y_test_encoded):.1f}%)")
    print(f"  Positive class (>50K):  {(y_test_encoded == 1).sum()} samples ({100*(y_test_encoded == 1).sum()/len(y_test_encoded):.1f}%)")
    print(f"  Class imbalance ratio: {(y_test_encoded == 0).sum() / (y_test_encoded == 1).sum():.2f}:1")
    
    print("\n" + "=" * 80)
    print("FINAL METRICS")
    print("=" * 80)
    print(f"\n{'Metric':<15} {'Logistic Reg':>15} {'Random Forest':>15}")
    print("-" * 47)
    print(f"{'Accuracy':<15} {metrics_lr['accuracy']:>15.4f} {metrics_rf['accuracy']:>15.4f}")
    print(f"{'Precision':<15} {metrics_lr['precision']:>15.4f} {metrics_rf['precision']:>15.4f}")
    print(f"{'Recall':<15} {metrics_lr['recall']:>15.4f} {metrics_rf['recall']:>15.4f}")
    print(f"{'F1-Score':<15} {metrics_lr['f1']:>15.4f} {metrics_rf['f1']:>15.4f}")
    print(f"{'ROC-AUC':<15} {metrics_lr['roc_auc']:>15.4f} {metrics_rf['roc_auc']:>15.4f}")
    
    print("\n" + "=" * 80)
    print("KEY OBSERVATIONS")
    print("=" * 80)
    
    if metrics_rf["f1"] > metrics_lr["f1"]:
        print("✓ Random Forest has higher F1-score (better balance of precision/recall)")
    else:
        print("✓ Logistic Regression has higher F1-score")
    
    print(f"✓ Model with higher ROC-AUC: {'Random Forest' if metrics_rf['roc_auc'] > metrics_lr['roc_auc'] else 'Logistic Regression'}")
    print(f"  RF ROC-AUC: {metrics_rf['roc_auc']:.4f} vs LR ROC-AUC: {metrics_lr['roc_auc']:.4f}")
    
    print("\n✓ Data leakage prevention:")
    print("  - Preprocessing fit ONLY on training data")
    print("  - Models trained ONLY on training data")
    print("  - Evaluation performed ONLY on official test data")
    print("  - No test information used during model selection")
    
    print("\n✓ Generated outputs:")
    print("  - figures/confusion_matrices.png")
    print("  - figures/roc_curves.png")
    
    print("\n" + "=" * 80)
    print("STAGE 4 COMPLETE")
    print("=" * 80)
    
    return {
        "train_size": len(y_train_encoded),
        "test_size": len(y_test_encoded),
        "n_features": len(feature_names),
        "metrics_lr": metrics_lr,
        "metrics_rf": metrics_rf,
        "test_df": test_df,
        "y_test_encoded": y_test_encoded,
    }


if __name__ == "__main__":
    results = main()
