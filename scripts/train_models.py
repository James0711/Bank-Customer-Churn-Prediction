"""Train and compare bank customer churn classification models.

Three models are evaluated with stratified cross-validation on the training
set. The model with the strongest cross-validated ROC-AUC is then assessed
once on the held-out test set. This avoids selecting a model by repeatedly
looking at test performance.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
TARGET = "Exited"
RANDOM_STATE = 42


def get_models() -> dict[str, object]:
    """Return the candidate models used for comparison."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calculate held-out test metrics at the default 0.50 threshold."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    return {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "f1": f1_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "accuracy": accuracy_score(y_test, predictions),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "probabilities": probabilities,
        "predictions": predictions,
    }


def feature_importance(model, feature_names: list[str]) -> pd.Series:
    """Return coefficients or impurity-based importance for a fitted model."""
    if isinstance(model, Pipeline):
        values = model.named_steps["model"].coef_[0]
        return pd.Series(values, index=feature_names).sort_values(key=abs, ascending=False)
    return pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)


def save_charts(results: pd.DataFrame, fitted: dict, evaluations: dict, y_test, best_name: str, importance: pd.Series) -> None:
    """Save model comparison, ROC, confusion-matrix and importance charts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = ["cv_roc_auc", "test_roc_auc", "f1", "precision", "recall"]
    labels = ["CV ROC-AUC", "Test ROC-AUC", "F1", "Precision", "Recall"]
    ax = results.set_index("model")[metrics].plot(kind="bar", figsize=(10, 5.5))
    ax.set_title("Bank Customer Churn — Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.legend(labels, ncols=3, frameon=False)
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5.5))
    for name, evaluation in evaluations.items():
        fpr, tpr, _ = roc_curve(y_test, evaluation["probabilities"])
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {evaluation['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random ranking (AUC = 0.500)")
    plt.title("Bank Customer Churn — ROC Curves")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate (recall)")
    plt.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "roc_curves.png", dpi=200)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        evaluations[best_name]["predictions"],
        display_labels=["Stayed", "Churned"],
        cmap="Blues",
        colorbar=False,
    )
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    top = importance.head(10).sort_values()
    plt.figure(figsize=(9, 5.5))
    colours = ["#c0392b" if value < 0 else "#2471a3" for value in top]
    top.plot(kind="barh", color=colours)
    plt.title(f"Most Influential Features — {best_name}")
    plt.xlabel("Coefficient" if isinstance(fitted[best_name], Pipeline) else "Importance")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=200)
    plt.close()


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted = {}
    evaluations = {}

    for name, model in get_models().items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(X_train, y_train)
        evaluation = evaluate_model(model, X_test, y_test)
        fitted[name] = model
        evaluations[name] = evaluation
        rows.append(
            {
                "model": name,
                "cv_roc_auc": cv_scores.mean(),
                "cv_roc_auc_std": cv_scores.std(),
                "test_roc_auc": evaluation["roc_auc"],
                "f1": evaluation["f1"],
                "precision": evaluation["precision"],
                "recall": evaluation["recall"],
                "accuracy": evaluation["accuracy"],
                "true_negatives": evaluation["true_negatives"],
                "false_positives": evaluation["false_positives"],
                "false_negatives": evaluation["false_negatives"],
                "true_positives": evaluation["true_positives"],
            }
        )

    results = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    best_name = results.loc[0, "model"]
    importance = feature_importance(fitted[best_name], list(X_train.columns))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    importance.rename("value").to_csv(REPORTS_DIR / "feature_importance.csv", index_label="feature")
    joblib.dump(fitted[best_name], MODELS_DIR / "best_model.joblib")
    save_charts(results, fitted, evaluations, y_test, best_name, importance)

    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected model (highest cross-validated ROC-AUC): {best_name}")
    print("\nTop influential features:")
    print(importance.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
