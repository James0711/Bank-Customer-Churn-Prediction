# Day 2 Notes — EDA Charts (30 Dec 2026)

Charts saved in reports/charts/ and combined in reports/day2_eda_dashboard.png.

1. Geography: Germany 32.4% churn vs Spain 16.7%, France 16.2%. Investigate service/pricing/competition differences; geography alone is not a cause.
2. Activity: inactive 26.9% vs active 14.3%. Engagement is the clearest early-warning signal for retention outreach.
3. Products: 1 product 27.7%, 2 products 7.6%, 3 products 82.7% (n=266), 4 products 100% (n=60). Non-linear relationship — a tree-based model should capture this better than plain logistic regression. Possible product-fit/mis-selling signal in 3-4 product groups.
4. Age: churn rises to 56.0% at 50-59, then 27.9% at 60+. Life-stage needs may differ; do not stereotype individual customers.
5. Gender: female 25.1% vs male 16.5% in this dataset. Flag for fairness review before any real-world use of sensitive attributes.
6. Age distribution confirms leavers skew older than stayers.

Modelling implications for Day 3-4: encode Geography/Gender, engineer BalanceSalaryRatio / TenureByAge / ZeroBalance, stratified split, compare Logistic Regression vs Random Forest/Gradient Boosting with ROC-AUC, F1, precision/recall.
