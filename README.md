# Explainable Machine Learning System for Adult Income Classification

## Project Overview

This project implements an explainable classical machine-learning system for binary income classification using the UCI Adult Income dataset.

The system predicts whether an individual's annual income exceeds $50,000 and goes beyond predictive performance by analyzing **why** the model makes its predictions.

The project combines:

- Data loading and validation
- Missing-value handling
- Numerical feature scaling
- Categorical feature encoding
- Logistic Regression as an interpretable baseline
- Random Forest as the primary nonlinear model
- Standard classification evaluation
- SHAP-based global and local explanations
- Fairness analysis across sex and race
- Automated unit testing

The primary objective is to demonstrate a complete and responsible machine-learning workflow in which model performance, interpretability, and fairness are considered together.

---

## Problem Statement

Machine-learning models can achieve strong predictive performance while remaining difficult to interpret.

For applications involving demographic and employment-related data, simply producing a prediction is not sufficient. It is important to understand:

1. Which features influence model predictions?
2. How strongly do different features contribute?
3. Why did the model make a particular prediction?
4. Do model predictions and error rates differ across demographic groups?
5. What limitations should be considered when interpreting the results?

This project addresses these questions using the UCI Adult Income dataset and SHAP-based explainability.

---

## Objectives

The main objectives are:

- Build a reliable binary classification pipeline.
- Preprocess mixed numerical and categorical data.
- Establish Logistic Regression as an interpretable baseline.
- Train a Random Forest model as the primary nonlinear classifier.
- Evaluate models using multiple classification metrics.
- Explain model behavior using SHAP.
- Identify globally influential features.
- Generate local explanations for individual predictions.
- Analyze model behavior across sex and race groups.
- Discuss ethical considerations and limitations.
- Validate the implementation using automated tests.

---

## Dataset

The project uses the **UCI Adult Income dataset**, a well-known benchmark dataset for binary income classification.

The target variable represents whether annual income is:

- `<=50K`
- `>50K`

The dataset contains demographic, educational, employment, and financial-related attributes.

### Main Features

The original dataset contains 14 input features:

- `age`
- `workclass`
- `fnlwgt`
- `education`
- `education-num`
- `marital-status`
- `occupation`
- `relationship`
- `race`
- `sex`
- `capital-gain`
- `capital-loss`
- `hours-per-week`
- `native-country`

The original UCI dataset files are preserved in the `data/` directory.

---

## Dataset Split

The official Adult dataset split is used:

| Dataset | Records |
|---|---:|
| Training set | 32,561 |
| Test set | 16,281 |
| Total | 48,842 |

The test set is kept separate from model training and is used for final model evaluation.

---

## Machine Learning Pipeline

The implemented workflow is:

```text
UCI Adult Dataset
        │
        ▼
Data Loading & Validation
        │
        ▼
Missing Value Handling
        │
        ▼
Feature Preprocessing
        │
        ├── Numerical Features
        │      ├── Median Imputation
        │      └── Standard Scaling
        │
        └── Categorical Features
               ├── Missing-value Imputation
               └── One-Hot Encoding
        │
        ▼
Model Training
        │
        ├── Logistic Regression
        │
        └── Random Forest
        │
        ▼
Model Evaluation
        │
        ├── Accuracy
        ├── Precision
        ├── Recall
        ├── F1-score
        └── ROC-AUC
        │
        ▼
Random Forest Explainability
        │
        ├── Global SHAP Importance
        ├── SHAP Summary / Beeswarm
        └── Local Predictions
        │
        ▼
Fairness Analysis
        │
        ├── Sex
        └── Race
```

---

## Project Structure

```text
Major_Project/
├── data/
│   ├── adult.data          # UCI Adult training set (32,561 records)
│   ├── adult.test          # UCI Adult test set (16,281 records)
│   ├── adult.names         # Dataset documentation
│   ├── old.adult.names     # Older documentation file
│   └── Index               # UCI repository index file
├── figures/
│   ├── confusion_matrices.png
│   ├── fairness_comparison.png
│   ├── roc_curves.png
│   ├── shap_beeswarm.png
│   ├── shap_global_bar.png
│   ├── shap_local_high_income.png
│   └── shap_local_low_income.png
├── reports/
│   ├── fairness_race.csv
│   ├── fairness_sex.csv
│   ├── fairness_summary.json
│   ├── shap_global_importance.csv
│   └── shap_summary.json
├── src/
│   ├── data_loader.py      # Dataset loading, validation, schema checking
│   ├── preprocessing.py    # Feature engineering, encoding, imputation
│   ├── models.py           # Logistic Regression and Random Forest builders
│   ├── evaluation.py       # Classification metrics and reporting
│   ├── explainability.py   # SHAP TreeExplainer utilities
│   └── fairness.py         # Group-based fairness metrics
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_explainability.py
├── run_stage4_experiment.py  # Stage 4: training and evaluation
├── run_stage5_shap.py        # Stage 5: SHAP explainability
├── run_stage6_fairness.py    # Stage 6: fairness analysis
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.9 or later
- The UCI Adult dataset files placed in `data/` (already included)

### Installing Dependencies

```bash
pip install -r requirements.txt
```

The project uses the following libraries:

| Library | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| numpy | Numerical computation |
| scikit-learn | Preprocessing, models, evaluation |
| shap | SHAP-based explainability |
| matplotlib | Plotting |
| seaborn | Statistical visualizations |
| jupyter | Notebook support |
| pytest | Automated testing |

---

## Running the Pipeline

Each stage is self-contained and can be run independently from the project root.

**Stage 4 — Training and Evaluation:**

```bash
python run_stage4_experiment.py
```

**Stage 5 — SHAP Explainability:**

```bash
python run_stage5_shap.py
```

**Stage 6 — Fairness Analysis:**

```bash
python run_stage6_fairness.py
```

Generated figures are saved to `figures/` and reports to `reports/`.

---

## Running Tests

```bash
pytest tests -v
```

The test suite covers:

- Data loading, schema validation, and missing-value handling
- Target normalization and binary encoding
- Preprocessing pipeline fitting and transformation
- Unknown categorical value handling
- Model builder correctness and reproducibility
- Prediction shapes and probability ranges
- Evaluation metric computation
- SHAP value normalization and shape validation
- Global and local SHAP explanation extraction
- Integration tests using the real UCI Adult dataset

---

## Generated Outputs

### Figures

| File | Description |
|---|---|
| `confusion_matrices.png` | Confusion matrices for Logistic Regression and Random Forest |
| `roc_curves.png` | ROC curves with AUC scores for both models |
| `shap_global_bar.png` | Bar chart of top 15 features by mean absolute SHAP value |
| `shap_beeswarm.png` | SHAP beeswarm summary plot showing value distributions |
| `shap_local_high_income.png` | Waterfall explanation for a high-income prediction |
| `shap_local_low_income.png` | Waterfall explanation for a low-income prediction |
| `fairness_comparison.png` | Group-level metric comparison across sex and race |

### Reports

| File | Description |
|---|---|
| `shap_global_importance.csv` | All features ranked by mean absolute SHAP value |
| `shap_summary.json` | Top-15 SHAP features and local example metadata |
| `fairness_sex.csv` | Group metrics for Male and Female groups |
| `fairness_race.csv` | Group metrics for all race groups in the dataset |
| `fairness_summary.json` | Full fairness analysis with demographic parity and equal opportunity metrics |

---

## Key Findings

### Model Performance
Evaluated on the official 16,281-record test set.

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.8530 | 0.8520 |
| Precision | 0.7306 | 0.7185 |
| Recall | 0.5985 | 0.6139 |
| F1-score | 0.6580 | 0.6621 |
| ROC-AUC | 0.9055 | 0.9019 |

Random Forest has slightly better recall and F1. Logistic Regression has slightly better accuracy, precision and ROC-AUC. The two are very close.

![ROC curves](figures/roc_curves.png)

![SHAP importance](figures/shap_global_bar.png)

### ### SHAP Explainability

SHAP (SHapley Additive exPlanations) was applied to the Random Forest model to attribute prediction contributions to individual features. Top features by mean absolute SHAP value include capital-gain, marital-status (Married-civ-spouse), age, education-num, and relationship (Husband). These associations are observed patterns in the data and do not establish causal relationships.

### Fairness Analysis

Group-level classification metrics were computed across sex and race. Observable differences in positive prediction rates and true-positive rates exist between groups. These differences reflect patterns in the training data and historical socioeconomic distributions. They do not imply that the model caused these outcomes, nor that differences are attributable solely to model behavior.

---

| Group | Records | Predicted >50K | True-positive rate |
|---|---|---|---|
| Male | 10,860 | 26.1% | 62.4% |
| Female | 5,421 | 8.3% | 55.6% |
| White | 13,946 | 21.6% | 62.0% |
| Black | 1,561 | 8.6% | 54.2% |
| Asian-Pac-Islander | 480 | 23.3% | 63.2% |
| Amer-Indian-Eskimo | 159 | 5.7% | 31.6% |
| Other | 135 | 8.9% | 40.0% |

The last two groups are small, so their figures are less reliable.

![Fairness comparison](figures/fairness_comparison.png)

## Ethical Considerations and Limitations

1. **Observational data**: The UCI Adult dataset records 1994 census data. Observed group differences in model predictions reflect historical patterns in income distribution, not universal truths or causal mechanisms.

2. **Sensitive attributes in features**: Sex and race are model inputs, so they can influence predictions. Other features, such as relationship (Husband/Wife), can also act as stand-ins for sex.

3. **No fairness intervention**: This project measures and reports group differences; it does not apply algorithmic debiasing. Reporting the differences transparently is a step toward responsible use.

4. **SHAP attribution is not causation**: High SHAP importance for a feature indicates a strong association between that feature's value and model output on this dataset. It does not establish that the feature causes income levels.

5. **Generalization limitations**: A model trained on 1994 US census data should not be applied to contemporary decisions without substantial reassessment of data currency, feature relevance, and fairness implications.

6. **Scope**: This project is an educational demonstration of explainable ML techniques. It is not intended for deployment in any decision-making system affecting individuals.
## Web app
    streamlit run app.py

The app trains a smaller Random Forest (`min_samples_leaf=5`) so it fits on free hosting. Its predictions differ somewhat from the model in the results table above.

## Data source
UCI Machine Learning Repository, Adult dataset (CC BY 4.0).

## Live demo
https://income-explainer-argha.streamlit.app
