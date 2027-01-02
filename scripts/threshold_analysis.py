"""Choose and evaluate churn-model operating thresholds.

Candidate thresholds are selected from out-of-fold predictions on the
training set, so the held-out test set is not used for tuning. The selected
operating points are then reported once on the test set.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
TARGET = "Exited"
RANDOM_STATE = 42


def metrics_at_threshold(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()
    return {
        "threshold": threshold,
        "flagged": int(predictions.sum()),
        "flagged_share": float(predictions.mean()),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def threshold_table(y_true, probabilities) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return pd.DataFrame(
        [metrics_at_threshold(y_true, probabilities, threshold) for threshold in thresholds]
    )


def choose_thresholds(train_table: pd.DataFrame) -> dict[str, float]:
    """Choose interpretable operating points from training predictions only."""
    balanced = train_table.loc[train_table["f1"].idxmax(), "threshold"]
    high_precision_candidates = train_table[train_table["precision"] >= 0.70]
    high_precision = (
        high_precision_candidates.sort_values("recall", ascending=False).iloc[0]["threshold"]
        if not high_precision_candidates.empty
        else balanced
    )
    high_recall_candidates = train_table[train_table["recall"] >= 0.70]
    high_recall = (
        high_recall_candidates.sort_values("precision", ascending=False).iloc[0]["threshold"]
        if not high_recall_candidates.empty
        else balanced
    )
    return {
        "High precision": float(high_precision),
        "Balanced (max F1)": float(balanced),
        "High recall": float(high_recall),
        "Default": 0.50,
    }


def risk_segments(y_true, probabilities) -> pd.DataFrame:
    """Summarise observed churn by predicted-risk band on the test set."""
    frame = pd.DataFrame({"actual": y_true, "probability": probabilities})
    frame["segment"] = pd.cut(
        frame["probability"],
        bins=[-0.001, 0.10, 0.30, 0.50, 1.0],
        labels=["Low (<10%)", "Moderate (10-30%)", "Elevated (30-50%)", "High (>=50%)"],
    )
    summary = frame.groupby("segment", observed=True).agg(
        customers=("actual", "size"),
        churned=("actual", "sum"),
        observed_churn_rate=("actual", "mean"),
        average_predicted_probability=("probability", "mean"),
    )
    summary["share_of_all_churners"] = summary["churned"] / frame["actual"].sum()
    return summary.reset_index()


def fairness_summary(test: pd.DataFrame, probabilities, threshold: float) -> pd.DataFrame:
    """Compare flagging and error rates across geography and gender groups."""
    frame = test.copy()
    frame["probability"] = probabilities
    frame["flagged"] = (frame["probability"] >= threshold).astype(int)
    frame["Geography"] = np.select(
        [frame["Geography_Germany"] == 1, frame["Geography_Spain"] == 1],
        ["Germany", "Spain"],
        default="France",
    )
    frame["Gender"] = np.where(frame["Gender_Male"] == 1, "Male", "Female")

    rows = []
    for attribute in ["Geography", "Gender"]:
        for group, subset in frame.groupby(attribute):
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "customers": len(subset),
                    "actual_churn_rate": subset[TARGET].mean(),
                    "flagged_rate": subset["flagged"].mean(),
                    "precision": precision_score(subset[TARGET], subset["flagged"], zero_division=0),
                    "recall": recall_score(subset[TARGET], subset["flagged"], zero_division=0),
                    "false_positive_rate": (
                        ((subset["flagged"] == 1) & (subset[TARGET] == 0)).sum()
                        / max((subset[TARGET] == 0).sum(), 1)
                    ),
                }
            )
    return pd.DataFrame(rows)


def save_charts(train_table: pd.DataFrame, segments: pd.DataFrame, chosen: dict[str, float]) -> None:
    plt.figure(figsize=(9, 5.5))
    for metric in ["precision", "recall", "f1"]:
        plt.plot(train_table["threshold"], train_table[metric], linewidth=2, label=metric.title())
    plt.axvline(chosen["Balanced (max F1)"], color="grey", linestyle="--", label="Balanced threshold")
    plt.title("Threshold Trade-off — Out-of-Fold Training Predictions")
    plt.xlabel("Probability threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "threshold_tradeoff.png", dpi=200)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.bar(segments["segment"], segments["customers"], color="#aed6f1", label="Customers")
    ax1.set_ylabel("Customers")
    ax2 = ax1.twinx()
    ax2.plot(
        segments["segment"],
        segments["observed_churn_rate"] * 100,
        color="#c0392b",
        marker="o",
        linewidth=2,
        label="Observed churn rate",
    )
    ax2.set_ylabel("Observed churn rate (%)")
    ax1.set_title("Predicted Risk Segments — Held-Out Test Set")
    ax1.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    plt.savefig(REPORTS_DIR / "risk_segments.png", dpi=200)
    plt.close()


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    # Out-of-fold probabilities imitate unseen customers while keeping all
    # threshold decisions inside the training data.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probabilities = cross_val_predict(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    train_table = threshold_table(y_train, oof_probabilities)
    chosen = choose_thresholds(train_table)

    model = joblib.load(MODEL_PATH)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    scenario_rows = []
    for scenario, threshold in chosen.items():
        train_metrics = metrics_at_threshold(y_train, oof_probabilities, threshold)
        test_metrics = metrics_at_threshold(y_test, test_probabilities, threshold)
        scenario_rows.append(
            {
                "scenario": scenario,
                "threshold": threshold,
                "train_flagged_share": train_metrics["flagged_share"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "train_f1": train_metrics["f1"],
                "test_flagged": test_metrics["flagged"],
                "test_flagged_share": test_metrics["flagged_share"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_true_positives": test_metrics["true_positives"],
                "test_false_positives": test_metrics["false_positives"],
                "test_false_negatives": test_metrics["false_negatives"],
            }
        )
    scenarios = pd.DataFrame(scenario_rows)
    segments = risk_segments(y_test, test_probabilities)
    fairness = fairness_summary(test, test_probabilities, chosen["Balanced (max F1)"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_table.to_csv(REPORTS_DIR / "threshold_analysis_train.csv", index=False)
    scenarios.to_csv(REPORTS_DIR / "threshold_scenarios.csv", index=False)
    segments.to_csv(REPORTS_DIR / "risk_segments.csv", index=False)
    fairness.to_csv(REPORTS_DIR / "fairness_summary.csv", index=False)
    save_charts(train_table, segments, chosen)

    print("Chosen thresholds (training data only):", chosen)
    print("\nThreshold scenarios:")
    print(scenarios.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nRisk segments:")
    print(segments.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nFairness summary at balanced threshold:")
    print(fairness.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
