# Beyond Transactions: Interpretable Machine Learning for Fraud Detection in Ethereum Accounts

**CSC-522 Final Project, Group 9**  
North Carolina State University, Spring 2026

**Authors:** Lawrence Arkoh · Hung Le · Amirali Rayegan

---

## Project Overview

This project develops a machine learning pipeline for detecting fraudulent Ethereum accounts using account-level transaction data. We compare nine classifier families (Logistic Regression, Decision Tree, KNN, SVM, ANN, Random Forest, AdaBoost, Gradient Boosting, LightGBM) in untuned and tuned configurations, evaluate four preprocessing strategies, and apply SHAP to explain model predictions.

**Best result:** LightGBM achieves F1=0.928 on the held-out test set.

**Kaggle Notebook:** https://www.kaggle.com/code/chonkywholesome/alda-project

---

## Repository Structure

```
.

├── alda-project.ipynb        # Notebook of this project 
├── README.md                  # This file
├── archive/
|   └──transaction-dataset.csv
└── figures/
    ├── shap_bar.png           # SHAP bar plot (top 20 features)
    └── shap_summary.png       # SHAP beeswarm plot (top 20 features)
```

---

## Dataset

**Source:** [Ethereum Fraud Detection Dataset](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)

- 9,841 Ethereum accounts (8,039 legitimate, 1,802 fraudulent)
- 82/18 class imbalance
- Features: transaction counts, timing patterns, Ether transfer statistics, ERC-20 token activity
- After preprocessing: 29 numeric features (7 zero-variance and 9 high-correlation features removed)

The current dataset is in this project or download the dataset from Kaggle and place the CSV in the same directory as the notebooks before running. 

---

## Setup Instructions

### Requirements

- Python 3.10+
- Jupyter Notebook or Kaggle environment

### Install dependencies

```bash
pip install numpy pandas scikit-learn imbalanced-learn lightgbm shap matplotlib seaborn openpyxl
```

Or install from requirements (if using a local environment):

```bash
pip install -r requirements.txt
```

### Running the notebooks
 
 
- Data loading and cleaning
- EDA and skewness analysis
- Preprocessing experiments (Exp A–D)
- Model training with 10-fold CV (all 9 model families, untuned + tuned)
- Hyperparameter tuning via GridSearchCV / RandomizedSearchCV
 
- Holdout test set evaluation for all 18 pipelines
- SHAP analysis on best model (tuned LightGBM)
- Feature ablation study
- SMOTE vs. no-SMOTE comparison on best model

> **Note:** Both notebooks were developed and run on Kaggle (GPU T4 x2). SVM and ANN tuning are computationally expensive and may take 30–60 minutes locally. LightGBM tuning with DART boosting type is also slow; set `verbose=-1` to suppress output.

---

## Novel Contributions

1. **Feature Engineering:** Four behaviorally motivated features derived from domain knowledge about Ethereum fraud patterns:
   - `sent_received_ratio` — proxy for one-directional fund flow
   - `unique_address_concentration` — breadth of counterparty interactions
   - `activity_lifespan_vs_frequency` — transaction rate relative to account age
   - `value_range_sent` — variability in sent transaction amounts

2. **SHAP Explainability:** Applied SHAP (SHapley Additive exPlanations) to the best model to produce global feature importance rankings and directional per-feature attribution, identifying `Unique_Received_From_Addresses` as the dominant fraud signal.

---

## Key Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **LightGBM** | **0.975** | 0.938 | **0.918** | **0.928** |
| LightGBM (tuned) | 0.975 | 0.949 | 0.906 | 0.927 |
| GB (tuned) | 0.972 | 0.932 | 0.909 | 0.920 |
| AdaBoost (tuned) | 0.970 | 0.929 | 0.903 | 0.916 |
| Random Forest | 0.970 | 0.931 | 0.897 | 0.914 |
| Logistic Regression | 0.868 | 0.584 | 0.891 | 0.706 |
| DummyClassifier | 0.822 | 0.000 | 0.000 | 0.000 |

---

## Reproducibility Notes

- All random seeds are fixed at `random_state=42`
- Train/test split: 80/20 stratified holdout (`random_state=42`)
- CV: `KFold(n_splits=10, shuffle=True, random_state=42)`
- Tuning metric: PR-AUC (`average_precision`)
- The test set is used only once for final evaluation; all tuning decisions are made on the training set
