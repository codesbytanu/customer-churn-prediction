"""
Customer Churn Prediction
-------------------------
Predicts whether a telecom customer will churn based on account and
service usage attributes, using the Kaggle "Telco Customer Churn" dataset.

Pipeline: load -> clean -> EDA -> feature engineering -> train/compare
models -> evaluate -> save results.

Run:
    python churn_model.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to file instead of displaying
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay
)

DATA_PATH = "data/telco_churn_synthetic.csv"  # swap for the real Kaggle CSV
OUT_DIR = "outputs"

import os
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------------
# 2. CLEAN DATA
# ---------------------------------------------------------------
# TotalCharges is stored as text and has blank entries for new customers
# (tenure = 0). Convert to numeric and fill blanks with 0.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])  # identifier, not predictive

print("\nMissing values after cleaning:")
print(df.isnull().sum().sum(), "total missing cells")

print("\nChurn distribution:")
print(df["Churn"].value_counts(normalize=True).round(3))

# ---------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (saved as images for the README/portfolio)
# ---------------------------------------------------------------
sns.set_style("whitegrid")

# Churn rate by contract type
plt.figure(figsize=(6, 4))
sns.barplot(
    data=df, x="Contract", y=(df["Churn"] == "Yes").astype(int),
    estimator=np.mean, errorbar=None, palette="Blues_d"
)
plt.ylabel("Churn Rate")
plt.title("Churn Rate by Contract Type")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/churn_by_contract.png", dpi=120)
plt.close()

# Tenure distribution by churn
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=20, palette="Set2")
plt.title("Tenure Distribution by Churn")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/tenure_by_churn.png", dpi=120)
plt.close()

# Monthly charges by churn
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette="Set2")
plt.title("Monthly Charges by Churn")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/charges_by_churn.png", dpi=120)
plt.close()

print(f"\nSaved 3 EDA charts to {OUT_DIR}/")

# ---------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------
target = "Churn"
y = (df[target] == "Yes").astype(int)
X = df.drop(columns=[target])

categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

# One-hot encode categoricals
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Scale numeric features
scaler = StandardScaler()
X_encoded[numeric_cols] = scaler.fit_transform(X_encoded[numeric_cols])

print(f"\nFeature matrix shape after encoding: {X_encoded.shape}")

# ---------------------------------------------------------------
# 5. TRAIN / TEST SPLIT
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------
# 6. TRAIN MODELS
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
    ),
}

results = []
best_model_name, best_model, best_f1 = None, None, -1

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    results.append({"model": name, "accuracy": acc, "f1_score": f1, "roc_auc": auc})
    print(f"\n{name}")
    print(f"  Accuracy : {acc:.3f}")
    print(f"  F1-score : {f1:.3f}")
    print(f"  ROC-AUC  : {auc:.3f}")
    print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model

print(f"\nBest model: {best_model_name} (F1 = {best_f1:.3f})")

# ---------------------------------------------------------------
# 7. SAVE RESULTS SUMMARY + CONFUSION MATRIX + ROC CURVE FOR BEST MODEL
# ---------------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
print(f"\nSaved model comparison table to {OUT_DIR}/model_comparison.csv")

best_preds = best_model.predict(X_test)
cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.title(f"Confusion Matrix — {best_model_name}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=120)
plt.close()

RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.title(f"ROC Curve — {best_model_name}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/roc_curve.png", dpi=120)
plt.close()

# ---------------------------------------------------------------
# 8. TOP FEATURE IMPORTANCE (if Random Forest is best)
# ---------------------------------------------------------------
if best_model_name == "Random Forest":
    importances = pd.Series(best_model.feature_importances_, index=X_encoded.columns)
    top10 = importances.sort_values(ascending=False).head(10)

    plt.figure(figsize=(7, 5))
    sns.barplot(x=top10.values, y=top10.index, palette="Blues_d")
    plt.title("Top 10 Feature Importances")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
    plt.close()
    print(f"\nTop churn driver: {top10.index[0]}")

print("\nDone. All charts and results saved in the outputs/ folder.")
