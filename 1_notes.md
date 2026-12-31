# Day 1 Notes — Data Understanding (30 Dec 2026)

- Dataset: Churn_Modelling.csv — 10,000 rows, 14 columns, 0 missing values, 0 duplicate CustomerIds.
- Target Exited: 2,037 churned (20.37%), 7,963 stayed.
- Geography: Germany 32.4% churn, Spain 16.7%, France 16.2%.
- Activity: inactive members 26.9% vs active 14.3%.
- Products: 1 -> 27.7%, 2 -> 7.6%, 3 -> 82.7% (n=266), 4 -> 100% (n=60). Non-linear; small groups need care.
- Age: churners average 44.8 years vs stayers 37.4; 50-59 band churns at 56.0%.
- Credit score, tenure, salary differ little between groups; balance is higher among churners on average (91,109 vs 72,745).
- Columns to drop before modelling: RowNumber, CustomerId, Surname (identifiers, no predictive meaning).
