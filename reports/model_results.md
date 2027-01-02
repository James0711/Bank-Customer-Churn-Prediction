# Model Results

## Approach

Logistic Regression, Random Forest and Gradient Boosting were compared using five-fold stratified cross-validation on the 8,000-row training set. Gradient Boosting was selected because it achieved the highest cross-validated ROC-AUC. Final metrics below are from the untouched 2,000-row test set at the default 0.50 probability threshold.

| Model | CV ROC-AUC | Test ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.8649 | 0.8747 | 0.5976 | 0.7871 | 0.4816 | 0.8680 |
| Random Forest | 0.8535 | 0.8501 | 0.5710 | 0.7821 | 0.4496 | 0.8625 |
| Logistic Regression | 0.8404 | 0.8436 | 0.5541 | 0.4354 | 0.7617 | 0.7505 |

## Selected model

Gradient Boosting ranked churn risk best overall. On the test set it correctly identified 196 of 407 churners and raised 53 false alarms. Its precision of 78.7% means most customers it flagged did churn, while recall of 48.2% means it missed just over half of actual churners at the default threshold.

Logistic Regression caught 310 of 407 churners, giving much higher recall, but it also produced 402 false positives. That trade-off may still be useful if a retention team has capacity for broader outreach and the cost of missing a churner is high.

## Influential features

The Gradient Boosting model relied most on:

1. `Age`
2. `NumOfProducts`
3. `IsActiveMember`
4. `Geography_Germany`
5. `SingleProduct`

Feature importance indicates predictive usefulness in this dataset; it does not establish causation.

## Limitations and next decisions

- The 0.50 threshold is a modelling default, not a business recommendation. Threshold tuning should reflect retention-team capacity, intervention cost and the value of retaining a customer.
- Results come from a public practice dataset and must not be presented as evidence about any real bank's customers.
- Sensitive attributes, including gender and geography, require fairness and policy review before real-world use.
- Hyperparameter tuning and probability calibration remain possible improvements.
