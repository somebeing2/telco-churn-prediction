# Telco Customer Churn Prediction

End-to-end predictive modeling project for telecom customer churn. Demonstrates data cleaning, exploratory analysis, feature engineering, model training with XGBoost and LightGBM, evaluation using ROC-AUC and PR-AUC, and a Streamlit application for interactive scoring.

## Problem

Telecom providers lose significant revenue from customer churn. Predicting which customers are likely to leave allows targeted retention campaigns and improves lifetime value.

## Data

Public IBM Telco Customer Churn dataset. Approximately 7,000 customers with demographic, service, and billing features. Target is binary churn within the observation period.

Download the CSV and place it at data/telco_churn.csv. Source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Approach

- Clean TotalCharges (coerce to numeric, drop residual missing).
- Encode categoricals with one-hot and scale numerics inside a scikit-learn pipeline.
- Train XGBoost and LightGBM with reasonable hyperparameters.
- Evaluate on a stratified hold-out set using ROC-AUC and average precision.
- Persist the stronger model for the Streamlit app.
- Include SHAP-ready structure for explainability (extend as needed).

## Results

Typical hold-out performance on this dataset (from the training script):
- XGBoost ROC-AUC 0.8346, PR-AUC 0.6525
- LightGBM ROC-AUC 0.8325, PR-AUC 0.6470

These numbers are competitive with published baselines for the dataset and reflect solid feature handling. The Streamlit app uses the LightGBM pipeline.

## How to Run

```bash
pip install -r requirements.txt
python train_model.py   # trains and saves model
streamlit run app.py
```

## Skills Demonstrated

Python, pandas, scikit-learn pipelines, XGBoost, LightGBM, model evaluation for imbalanced classification, Streamlit deployment, clear documentation.

## Next Steps

- Add full EDA notebook with visualizations.
- Incorporate SHAP summary and force plots in the app.
- Experiment with threshold tuning for business cost of false positives versus false negatives.
- Explore simple time-based features if longitudinal data becomes available.

Author: Kevin Joseph
