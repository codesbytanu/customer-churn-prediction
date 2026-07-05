# Customer Churn Prediction

Predicts whether a telecom customer will churn, using account details and
service usage patterns (contract type, tenure, monthly charges, support
services, etc.). Built as an end-to-end classification project: data
cleaning, EDA, feature engineering, model comparison, and evaluation.

## Dataset

[Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
7,043 customers, 21 features, binary churn label (~26.5% churn rate in the
real dataset).

> Note: `data/telco_churn_synthetic.csv` in this repo is a synthetic
> stand-in generated to develop the pipeline offline. Download the real
> CSV from the Kaggle link above and place it at that same path to
> reproduce the actual reported results.

## Approach

1. **Cleaning** — converted `TotalCharges` from text to numeric, handled
   blank values for customers with zero tenure.
2. **EDA** — visualized churn rate by contract type, tenure distribution,
   and monthly charges by churn status.
3. **Feature engineering** — one-hot encoded categorical variables,
   standardized numeric features.
4. **Modeling** — trained and compared Logistic Regression and Random
   Forest, using class-weighting to handle the ~3:1 class imbalance.
5. **Evaluation** — accuracy, F1-score, ROC-AUC, confusion matrix, and
   feature importance for the best model.

## Results

| Model               | Accuracy | F1-score | ROC-AUC |
|---------------------|----------|----------|---------|
| Logistic Regression | 0.68     | 0.57     | 0.79    |
| Random Forest        | 0.68     | 0.55     | 0.79    |

*(Results above are from the synthetic dataset for pipeline development —
rerun on the real Kaggle CSV before citing final numbers anywhere.)*

Top churn drivers identified: contract type (month-to-month customers
churn far more than annual/biennial), tenure, and lack of tech
support/online security add-ons.

## Charts

See `outputs/` for:
- `churn_by_contract.png`
- `tenure_by_churn.png`
- `charges_by_churn.png`
- `confusion_matrix.png`
- `roc_curve.png`
- `feature_importance.png`

## Run it yourself

```bash
pip install -r requirements.txt
python churn_model.py
```

## Tech stack

Python, pandas, scikit-learn, matplotlib, seaborn
