# Threshold Tuning and Retention Recommendations

## Method

Candidate thresholds were selected from out-of-fold predictions on the 8,000-row training set. This prevents the held-out test set from influencing the operating point. The preselected thresholds were then evaluated once on the 2,000-row test set.

## Operating-point scenarios

| Scenario | Threshold | Test customers flagged | Precision | Recall | F1 | Churners caught | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| High precision | 0.40 | 328 (16.4%) | 70.4% | 56.8% | 0.629 | 231 | 97 |
| Balanced | 0.34 | 381 (19.1%) | 65.9% | 61.7% | 0.637 | 251 | 130 |
| High recall | 0.23 | 530 (26.5%) | 56.4% | 73.5% | 0.638 | 299 | 231 |
| Default | 0.50 | 249 (12.5%) | 78.7% | 48.2% | 0.598 | 196 | 53 |

## Recommendation

Use **0.34 as the balanced default threshold** for this portfolio project. Compared with the conventional 0.50 threshold, it catches 55 additional churners on the test set while adding 77 false alarms, improving recall from 48.2% to 61.7% and F1 from 0.598 to 0.637.

The final business threshold should still depend on:

- How many customers the retention team can contact well.
- The cost and intrusiveness of each intervention.
- The expected value of retaining a customer.
- Whether outreach is personal, digital or automated.

Use approximately **0.23** when missing churners is costly and capacity is available. Use approximately **0.40** when outreach capacity is constrained and precision matters more.

## Risk segments

| Predicted-risk segment | Customers | Observed churn rate | Share of all churners |
|---|---:|---:|---:|
| Low (<10%) | 959 | 4.1% | 9.6% |
| Moderate (10–30%) | 620 | 16.6% | 25.3% |
| Elevated (30–50%) | 172 | 40.1% | 17.0% |
| High (≥50%) | 249 | 78.7% | 48.2% |

The highest-risk 12.5% of test customers contained 48.2% of all churners. Customers scoring at least 30% represented 21.1% of the test set and contained 65.1% of churners.

## Retention actions

1. **High risk (≥50%):** prioritise personal outreach, service review and problem resolution. Do not assume price discounts are the answer without understanding the customer's reason for disengagement.
2. **Elevated risk (30–50%):** use targeted relationship-manager contact, product-use prompts and relevant second-product conversations where suitable.
3. **Moderate risk (10–30%):** use lower-cost digital engagement, activity reminders and education, then monitor changes in activity and balances.
4. **Low risk (<10%):** maintain normal service quality and periodic monitoring; avoid unnecessary retention spending.
5. **Actionable signals:** investigate inactivity and single-product holding because they can be addressed through service and engagement. Age, gender and geography should not be used as reasons to withdraw service or treat customers unfairly.

## Fairness check

At the balanced threshold, flagging and false-positive rates were higher for Germany and female customers, reflecting higher actual churn rates for those groups in this public dataset as well as model behaviour. Precision was broadly similar across groups, but recall and false-positive rates differed. A real deployment would require fairness, privacy, policy and customer-harm review, monitoring by group, and human accountability for interventions.

## Limitations

- This is a public practice dataset, not evidence about any real bank's customers.
- Thresholds were selected to illustrate operating trade-offs, not from a real retention budget or customer-value model.
- The model predicts association with churn; it does not prove that an intervention will prevent churn.
- A production system would need calibration, drift monitoring, intervention testing and periodic retraining.
