# Feature Preparation Notes

## Objective

Convert the raw bank customer churn dataset into numeric, model-ready features and create training and test sets that preserve the overall churn rate.

## Transformations

- Removed `RowNumber`, `CustomerId`, and `Surname` because identifiers do not generalise to new customers.
- Created `BalanceSalaryRatio` to express balance relative to estimated salary.
- Created `ZeroBalance` to identify customers holding no balance.
- Created `TenureByAge` to express banking tenure relative to age.
- Created `BalancePerProduct` to express average balance across products held.
- Created `SingleProduct` to identify customers holding only one product.
- One-hot encoded `Geography` and `Gender`, using France and Female as dropped reference categories.

## Dataset split

- Training set: 8,000 customers; churn rate 20.38%.
- Test set: 2,000 customers; churn rate 20.35%.
- Split method: stratified 80/20 split with `random_state=42`.
- Prepared files: `data/processed/train.csv` and `data/processed/test.csv`.

## Validation

- Model-ready data contains 16 numeric predictors plus the `Exited` target.
- No missing values remain in either split.
- No identifier or text columns remain.
- Scaling has not been applied to the saved files. It will be fitted inside the modelling pipeline using training data only, preventing test-set leakage.

## Fairness note

`Gender_Male` is retained for model comparison. A fairness review is required before sensitive attributes are used in any real-world retention decision.
