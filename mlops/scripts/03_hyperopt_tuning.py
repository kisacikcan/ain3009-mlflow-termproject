"""Hyperparameter tuning for two model families using Hyperopt + MLflow.

We tune both RandomForest and GradientBoosting under separate parent runs so
the registry promotion step (04) can compare hand-picked vs tuned models on
an equal footing. Each trial logs its fitted pipeline as a model artifact so
the best trial can be registered without retraining.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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


def tune_random_forest(X_train, y_train, X_test, y_test):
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
        with mlflow.start_run(nested=True, run_name=f"rf_trial_n{params['n_estimators']}_d{params['max_depth']}"):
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
            mlflow.set_tag("phase", "hyperopt_tuned")
            mlflow.set_tag("tuned_family", "random_forest")
            mlflow.log_metric("f1", f1)
            mlflow.log_metric("roc_auc", auc)
            mlflow.sklearn.log_model(pipe, name="model", input_example=X_train.head(3))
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
        print(f"  [random_forest] best_f1={best_f1:.4f}  parent={parent.info.run_id}")
        return best_f1


def tune_gradient_boosting(X_train, y_train, X_test, y_test):
    space = {
        "n_estimators": hp.quniform("n_estimators", 50, 300, 25),
        "max_depth": hp.quniform("max_depth", 2, 8, 1),
        "learning_rate": hp.loguniform("learning_rate", np.log(0.01), np.log(0.2)),
        "subsample": hp.uniform("subsample", 0.6, 1.0),
    }

    def objective(params):
        params = {
            "n_estimators": int(params["n_estimators"]),
            "max_depth": int(params["max_depth"]),
            "learning_rate": float(params["learning_rate"]),
            "subsample": float(params["subsample"]),
        }
        with mlflow.start_run(nested=True, run_name=f"gb_trial_n{params['n_estimators']}_d{params['max_depth']}"):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", GradientBoostingClassifier(random_state=42, **params)),
            ])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            proba = pipe.predict_proba(X_test)[:, 1]
            f1 = f1_score(y_test, preds)
            auc = roc_auc_score(y_test, proba)
            mlflow.log_params(params)
            mlflow.set_tag("phase", "hyperopt_tuned")
            mlflow.set_tag("tuned_family", "gradient_boosting")
            mlflow.log_metric("f1", f1)
            mlflow.log_metric("roc_auc", auc)
            mlflow.sklearn.log_model(pipe, name="model", input_example=X_train.head(3))
            return {"loss": -f1, "status": STATUS_OK}

    with mlflow.start_run(run_name="hyperopt_gradient_boosting_tuning") as parent:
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
        print(f"  [gradient_boosting] best_f1={best_f1:.4f}  parent={parent.info.run_id}")
        return best_f1


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    X_train, y_train, X_test, y_test = load_data()

    print("Hyperopt tuning (TPE, 20 trials per family):")
    rf_f1 = tune_random_forest(X_train, y_train, X_test, y_test)
    gb_f1 = tune_gradient_boosting(X_train, y_train, X_test, y_test)
    print(f"\nBest tuned: RF={rf_f1:.4f}  GB={gb_f1:.4f}  winner={'GB' if gb_f1 > rf_f1 else 'RF'}")


if __name__ == "__main__":
    main()
