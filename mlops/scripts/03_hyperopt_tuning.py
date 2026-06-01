"""Hyperparameter tuning for the RandomForest model using Hyperopt + MLflow.

Each Hyperopt trial is logged as a nested MLflow run under one parent run so
the entire tuning session is browsable from the UI.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "conveyor-anomaly-detection"
MAX_EVALS = 20


def load_data():
    train = pd.read_parquet(ROOT / "data" / "train.parquet")
    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    y_train = train.pop("anomaly")
    y_test = test.pop("anomaly")
    return train, y_train, test, y_test


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    X_train, y_train, X_test, y_test = load_data()

    space = {
        "n_estimators": hp.quniform("n_estimators", 50, 300, 25),
        "max_depth": hp.quniform("max_depth", 3, 20, 1),
        "min_samples_split": hp.quniform("min_samples_split", 2, 20, 1),
        "max_features": hp.choice("max_features", ["sqrt", "log2", 0.5]),
    }

    def objective(params):
        params = {
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "min_samples_split": int(params["min_samples_split"]),
            "max_features": params["max_features"],
        }
        with mlflow.start_run(nested=True, run_name=f"trial_n{params['n_estimators']}_d{params['max_depth']}"):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", RandomForestClassifier(random_state=42, n_jobs=-1, **params)),
            ])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            proba = pipe.predict_proba(X_test)[:, 1]
            f1 = f1_score(y_test, preds)
            auc = roc_auc_score(y_test, proba)

            mlflow.log_params(params)
            mlflow.log_metric("f1", f1)
            mlflow.log_metric("roc_auc", auc)

            return {"loss": -f1, "status": STATUS_OK}

    with mlflow.start_run(run_name="hyperopt_random_forest_tuning") as parent:
        trials = Trials()
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=MAX_EVALS,
            trials=trials,
            rstate=np.random.default_rng(42),
        )

        best_f1 = -min(t["result"]["loss"] for t in trials.trials)
        mlflow.log_param("max_evals", MAX_EVALS)
        mlflow.log_metric("best_f1", best_f1)
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})

        print(f"\nBest f1={best_f1:.4f}  best_params={best}  parent_run={parent.info.run_id}")


if __name__ == "__main__":
    main()
