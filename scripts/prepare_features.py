"""Prepare model-ready features for bank customer churn prediction.

The raw dataset is transformed into numeric features and split into
stratified training and test sets. Scaling is intentionally left for the
modelling pipeline so that it is fitted on training data only.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

IDENTIFIER_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLUMNS = ["Geography", "Gender"]
TARGET_COLUMN = "Exited"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a model-ready copy of the raw churn dataset."""
    features = df.copy()

    # Identifiers describe individual records; they do not generalise to
    # new customers and could encourage the model to memorise the data.
    features = features.drop(columns=IDENTIFIER_COLUMNS)

    # Business-informed features derived from existing customer attributes.
    features["BalanceSalaryRatio"] = features["Balance"] / (
        features["EstimatedSalary"] + 1
    )
    features["ZeroBalance"] = (features["Balance"] == 0).astype(int)
    features["TenureByAge"] = features["Tenure"] / features["Age"]
    features["BalancePerProduct"] = features["Balance"] / features["NumOfProducts"]
    features["SingleProduct"] = (features["NumOfProducts"] == 1).astype(int)

    # Convert text categories into numeric indicator columns. Dropping the
    # first category avoids redundant columns for linear models.
    features = pd.get_dummies(
        features,
        columns=CATEGORICAL_COLUMNS,
        drop_first=True,
        dtype=int,
    )

    return features


def split_features(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create stratified 80/20 training and test sets."""
    train, test = train_test_split(
        features,
        test_size=0.20,
        random_state=42,
        stratify=features[TARGET_COLUMN],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    raw = pd.read_csv(RAW_DATA_PATH)
    features = engineer_features(raw)
    train, test = split_features(features)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)

    print(f"Raw data: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    print(
        f"Model-ready data: {features.shape[0]:,} rows x "
        f"{features.shape[1]} columns (including target)"
    )
    print(f"Training set: {train.shape[0]:,} rows; churn rate {train[TARGET_COLUMN].mean():.2%}")
    print(f"Test set: {test.shape[0]:,} rows; churn rate {test[TARGET_COLUMN].mean():.2%}")
    print("Features:", ", ".join(column for column in features.columns if column != TARGET_COLUMN))


if __name__ == "__main__":
    main()
