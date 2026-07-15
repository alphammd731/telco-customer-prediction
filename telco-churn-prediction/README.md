# Telco Customer Churn Prediction

Predicting which telecom customers are likely to cancel their service, so the business can act on retention *before* they leave — not after.

## Problem

Customer acquisition costs far more than retention. This project builds a classification model that flags high-risk customers early, using the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 20 features).

## Approach

1. **Data Cleaning** — fixed data types, handled missing `TotalCharges`, removed duplicates, sanity-checked inconsistent records (e.g. customers with `tenure=0` but non-zero charges).
2. **EDA** — churn-rate breakdown across every categorical feature, each with a business-facing insight and recommendation (see notebook).
3. **Feature Engineering & Selection** — created `AvgMonthlySpend`; ranked candidate features with **Mutual Information** and **Random Forest importance**; selected the top 11.
4. **Modeling** — trained and compared 6 classifiers: Logistic Regression, SVM, KNN, Naive Bayes, Random Forest, XGBoost.
5. **Evaluation** — since the dataset is imbalanced (~73% / 27%), models are ranked by **F1-score on the churn class**, not raw accuracy, with full precision/recall/ROC-AUC reporting.
6. **Cross-Validation** — Stratified 5-Fold to confirm results aren't a lucky train/test split.
7. **Hyperparameter Tuning** — `GridSearchCV` (`scoring='f1'`) on the top 3 models identified by cross-validation.
8. **Final Selection** — best tuned model evaluated on a held-out test set with confusion matrix and ROC curve.

## Key Result

| Metric (churn class) | Score |
|---|---|
| F1-score | 0.60 |
| Recall | 0.73 |
| ROC-AUC | 0.82 |

**Why this matters:** an earlier version of this project picked a model based on raw accuracy alone, which only reached ~0.57 recall on the churn class — meaning it missed nearly half of the customers who actually left. Ranking models by F1/recall instead surfaced a model that catches significantly more real churners, at the cost the business is willing to pay (some extra false alarms) — the right tradeoff for a retention campaign.

## Business Recommendations

- Prioritize retention outreach for **month-to-month contract** customers and those with **low tenure** — these segments show the strongest churn signal.
- Bundle or discount **Online Security / Tech Support / Device Protection** — customers without these add-ons churn noticeably more.
- Encourage **Electronic Check** users toward automatic payment methods.
- Score active customers monthly with the final model and route high-risk flags into the retention actions above.

## Repository Structure

```
telco-churn-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── notebook/
│   └── telco_churn_prediction.ipynb
└── data/
    └── Telco_customers_churn.csv
```

## How to Run

```bash
git clone <your-repo-url>
cd telco-churn-prediction
pip install -r requirements.txt
jupyter notebook notebook/telco_churn_prediction.ipynb
```
Run **Kernel → Restart & Run All** to reproduce every result from scratch.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn

## Dataset Source

IBM Telco Customer Churn dataset, publicly available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
