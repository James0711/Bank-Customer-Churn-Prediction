# Bank Customer Churn Prediction

**Problem:** Banks lose revenue when customers leave. This project predicts which customers are likely to churn so retention teams can act before they exit.

**Author:** Eche James Ngbede — data professional with banking experience, positioning into data science.

**Data:** Public Bank Customer Churn dataset (`Churn_Modelling.csv`), 10,000 customers. Target: `Exited` (1 = left, 0 = stayed). This is a public practice dataset, not employer or customer data.

**Status:** Data profiling and exploratory data analysis (EDA) complete. Feature preparation and modelling are next — no model results are claimed yet.

![Bank Customer Churn — EDA Dashboard](reports/eda_dashboard.png)

## Key findings so far

- 10,000 rows, 14 columns, no missing values, no duplicate `CustomerId`s.
- Churn rate: **20.37%** (2,037 of 10,000) — moderately imbalanced, so accuracy alone will not be used to judge the model.
- **Inactivity is the clearest early-warning signal:** inactive members churn at 26.9% vs 14.3% for active members.
- Germany churns at 32.4% vs France 16.2% and Spain 16.7%. Geography is a place to investigate, not a proven cause.
- Product count is non-linear: 2 products = 7.6% churn (most stable), 1 product = 27.7%, 3 products = 82.7% (n=266), 4 products = 100% (n=60). The small 3–4 product groups need investigation and should not be over-claimed.
- Customers who left are older on average (44.8 vs 37.4 years); churn peaks in the 50–59 age band (56.0%).
- Female customers churn at 25.1% vs 16.5% for male customers in this dataset. This is flagged for a fairness review before any real-world use of sensitive attributes.

## Feature preparation

Identifiers (`RowNumber`, `CustomerId`, `Surname`) were removed, categorical variables were one-hot encoded, and five business-informed features were engineered: `BalanceSalaryRatio`, `ZeroBalance`, `TenureByAge`, `BalancePerProduct`, and `SingleProduct`. The resulting dataset contains 16 numeric predictors plus the target. A stratified 80/20 split produced 8,000 training rows (20.38% churn) and 2,000 test rows (20.35% churn). Scaling will be fitted inside the modelling pipeline on training data only to prevent leakage.

## Project structure

```text
data/        Churn_Modelling.csv, processed/train.csv, processed/test.csv
notebooks/   01_day1_data_understanding.ipynb
             02_day2_eda_charts.ipynb
             03_feature_preparation.ipynb
reports/     eda_dashboard.png, feature_preparation_notes.md, charts/
scripts/     make_eda_dashboard.py, prepare_features.py

## Plan

EDA → feature engineering → Logistic Regression baseline → Random Forest / Gradient Boosting → evaluation with ROC-AUC, F1, precision and recall on held-out data → retention recommendations.

## Tools

Python, Pandas, NumPy, scikit-learn, Matplotlib, Jupyter.
