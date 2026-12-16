import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
import shap
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/telco_churn.csv")

# Basic cleaning
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])

# Target
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# Features
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

# Identify columns
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ]
)

# Models
models = {
    "xgboost": xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, eval_metric="logloss"),
    "lightgbm": lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1),
}

# Train and evaluate
results = {}
for name, model in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    results[name] = {"auc": auc, "ap": ap, "pipe": pipe}
    print(f"{name}: ROC-AUC={auc:.4f}, PR-AUC={ap:.4f}")
    print(classification_report(y_test, y_pred))

# Save best model (LightGBM typically strong)
best_pipe = results["lightgbm"]["pipe"]
joblib.dump(best_pipe, "models/churn_model.joblib")
print("Model saved to models/churn_model.joblib")

# SHAP example (optional, can be heavy)
# explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
# ... 

print("Training complete.")
