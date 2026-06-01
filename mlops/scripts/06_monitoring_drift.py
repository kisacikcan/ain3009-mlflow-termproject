"""Simulate incoming production traffic and log drift metrics to MLflow.

Splits the held-out test set into sequential "monitoring windows" to emulate
streaming traffic, then for each window logs a PSI (Population Stability
Index) per feature and tracks how the model's F1 evolves over time. Drift
above 0.2 PSI is the conventional warning threshold.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "conveyor-anomaly-monitoring"
MODEL_URI = "models:/conveyor-anomaly-detector@production"
N_WINDOWS = 5


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1-D distributions."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    eps = 1e-6
    e_hist, _ = np.histogram(expected, bins=edges)
    a_hist, _ = np.histogram(actual, bins=edges)
    e_pct = e_hist / max(e_hist.sum(), 1) + eps
    a_pct = a_hist / max(a_hist.sum(), 1) + eps
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    train = pd.read_parquet(ROOT / "data" / "train.parquet")
    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    y_train_features = train.drop(columns=["anomaly"])
    y_test = test.pop("anomaly")

    # Inject synthetic drift into the second half: scale current/torque +15%.
    drift_cols = [c for c in test.columns if "actual" in c]
    drift_mask = test.index >= len(test) // 2
    test.loc[drift_mask, drift_cols] *= 1.15

    model = mlflow.pyfunc.load_model(MODEL_URI)
    windows = np.array_split(test.index, N_WINDOWS)

    with mlflow.start_run(run_name="drift_monitoring_simulation") as run:
        mlflow.log_param("model_uri", MODEL_URI)
        mlflow.log_param("n_windows", N_WINDOWS)
        mlflow.log_param("synthetic_drift", "1.15x current/torque after window 2")

        for i, idx in enumerate(windows):
            window_X = test.loc[idx]
            window_y = y_test.loc[idx]
            preds = model.predict(window_X)
            f1 = f1_score(window_y, preds, zero_division=0)

            psi_scores = {
                f"psi_{col}": psi(y_train_features[col].values, window_X[col].values)
                for col in drift_cols
            }
            mean_psi = float(np.mean(list(psi_scores.values())))

            mlflow.log_metric("f1", f1, step=i)
            mlflow.log_metric("mean_psi", mean_psi, step=i)
            for k, v in psi_scores.items():
                mlflow.log_metric(k, v, step=i)

            drift_flag = "DRIFT" if mean_psi > 0.2 else "ok"
            print(f"window {i}: f1={f1:.4f}  mean_psi={mean_psi:.4f}  [{drift_flag}]")

        print(f"\nrun_id={run.info.run_id}")


if __name__ == "__main__":
    main()
