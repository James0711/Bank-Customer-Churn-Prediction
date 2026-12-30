# Bank Customer Churn Prediction

**Problem:** Banks lose revenue when customers leave. This project predicts which customers are likely to churn so retention teams can act before they exit.

**Author:** Eche Ngbede — data professional with banking experience, positioning into data science.

**Data:** Public Bank Customer Churn dataset (Churn_Modelling.csv), 10,000 customers. Target: `Exited` (1 = left, 0 = stayed). This is a public practice dataset, not employer/customer data.

**Status:** Day 1 complete — data loaded and profiled. Modelling in progress.

## Day 1 findings
- 10,000 rows, 14 columns, no missing values, no duplicate CustomerIds.
- Churn rate: 20.37% (2,037 of 10,000) — moderately imbalanced, so accuracy alone will not be used.
- Germany churns at 32.4% vs France 16.2% and Spain 16.7%.
- Inactive members churn at 26.9% vs active members at 14.3%.
- Product count is non-linear: 2 products = 7.6% churn (most stable), 1 product = 27.7%, 3 products = 82.7%, 4 products = 100% (small groups — investigate, do not over-claim).
- Customers who left are older on average (44.8 vs 37.4 years); churn peaks in the 50-59 age band (56.0%).

## Plan
EDA -> feature engineering -> Logistic Regression baseline -> Random Forest / Gradient Boosting -> evaluation with ROC-AUC, F1, precision/recall on held-out data -> retention recommendations.

## Tools
Python, Pandas, NumPy, scikit-learn, Matplotlib/Seaborn, Jupyter.
