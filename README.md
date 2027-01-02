# Bank Customer Churn Prediction

**Problem:** Banks lose revenue when customers leave. This project predicts which customers are likely to churn so retention teams can act before they exit.

**Author:** Eche James Ngbede — data professional with banking experience, positioning into data science.

**Data:** Public Bank Customer Churn dataset (`Churn_Modelling.csv`), 10,000 customers. Target: `Exited` (1 = left, 0 = stayed). This is a public practice dataset, not employer or customer data.

**Status:** Complete portfolio project covering data profiling, EDA, feature preparation, model comparison, threshold tuning, fairness review and retention recommendations. Gradient Boosting achieved 0.875 ROC-AUC on the held-out test set.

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

## Model comparison

Logistic Regression, Random Forest and Gradient Boosting were compared with five-fold stratified cross-validation. Gradient Boosting achieved the highest cross-validated ROC-AUC (0.865) and, on the untouched test set, ROC-AUC of 0.875, precision of 0.787, recall of 0.482 and F1 of 0.598 at the default 0.50 threshold. Logistic Regression caught more churners (recall 0.762) but produced many more false positives (precision 0.435), illustrating the operating-point trade-off a retention team must decide.

![Bank Customer Churn — Model Comparison](reports/model_comparison.png)

## Threshold and retention recommendation

Thresholds were selected from out-of-fold training predictions, not tuned on the test set. A balanced threshold of **0.34** flagged 19.1% of test customers, caught 251 of 407 churners, and achieved precision of 0.659, recall of 0.617 and F1 of 0.637. A high-recall threshold of 0.23 caught 73.5% of churners but flagged 26.5% of customers; a high-precision threshold of 0.40 flagged 16.4% with precision of 0.704. The recommended operating point therefore depends on retention capacity, intervention cost and customer value.

Customers scoring at least 50% represented only 12.5% of the test set but contained 48.2% of churners, making them the priority for personal outreach. Elevated-risk customers should receive targeted engagement, moderate-risk customers lower-cost digital prompts, and low-risk customers normal service monitoring. Inactivity and single-product holding are actionable service signals; sensitive attributes require fairness review and must not be used to withdraw service.

![Bank Customer Churn — Risk Segments](reports/risk_segments.png)

## Project structure

```text
data/        Churn_Modelling.csv, processed/train.csv, processed/test.csv
models/      best_model.joblib
notebooks/   01_data_understanding.ipynb
             02_eda_charts.ipynb
             03_feature_preparation.ipynb
             04_model_training.ipynb
             05_threshold_and_retention.ipynb
reports/     eda_dashboard.png, model_comparison.png, roc_curves.png,
             confusion_matrix.png, feature_importance.png,
             threshold_tradeoff.png, risk_segments.png,
             model_results.md, retention_recommendations.md, charts/
scripts/     make_eda_dashboard.py, prepare_features.py,
             train_models.py, threshold_analysis.py
```

## Limitations

This project uses a public practice dataset and does not describe any real bank's customers. Feature importance and risk scores show association, not causation or proof that an intervention will prevent churn. Production use would require probability calibration, fairness and privacy review, intervention testing, drift monitoring and periodic retraining.

## Tools

Python, Pandas, NumPy, scikit-learn, Matplotlib, Jupyter.
