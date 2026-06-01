"""Train several anomaly-detection models and log every run to MLflow.

Each model variant is a separate MLflow run under one experiment, with
parameters, metrics, and the fitted sklearn pipeline logged as artifacts.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
ARTIFACT_DIR = ROOT / "artifacts" / "mlruns"
EXPERIMENT = "conveyor-anomaly-detection"


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train = pd.read_parquet(ROOT / "data" / "train.parquet")
    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    y_train = train.pop("anomaly")
    y_test = test.pop("anomaly")
    return train, y_train, test, y_test


def evaluate(model, X_test, y_test) -> dict[str, float]:
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def run_experiment(name: str, estimator, params: dict, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=name) as run:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)

        mlflow.log_params(params)
        mlflow.log_param("model_family", name)
        mlflow.set_tag("phase", "hand_picked")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model", input_example=X_train.head(3))

        print(f"[{name}] run_id={run.info.run_id}  f1={metrics['f1']:.4f}  auc={metrics['roc_auc']:.4f}")
        return run.info.run_id, metrics


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    X_train, y_train, X_test, y_test = load_data()

    variants = [
        ("random_forest_small", RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42),
         {"n_estimators": 50, "max_depth": 6}),
        ("random_forest_large", RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
         {"n_estimators": 200, "max_depth": 12}),
        ("gradient_boosting_shallow", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42),
         {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1}),
        ("gradient_boosting_deep", GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42),
         {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05}),
        ("logistic_regression", LogisticRegression(max_iter=500, C=1.0, random_state=42),
         {"max_iter": 500, "C": 1.0}),
    ]

    results = []
    for name, est, params in variants:
        run_id, metrics = run_experiment(name, est, params, X_train, y_train, X_test, y_test)
        results.append((name, run_id, metrics["f1"]))

    print("\nSummary:")
    for name, run_id, f1 in sorted(results, key=lambda r: -r[2]):
        print(f"  {name:30s}  f1={f1:.4f}  run_id={run_id}")


if __name__ == "__main__":
    main()
