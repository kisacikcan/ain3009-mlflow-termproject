"""Simulate streaming traffic and log many kinds of drift to MLflow.

The held out test set is split into 5 windows in order. Each window gets a
different kind of drift, so we can see how PSI and F1 react to each one:

  Window 0: clean baseline, no injection
  Window 1: gradual drift, linear ramp 1.0 to 1.10 on torque columns
  Window 2: sudden shift, all current and torque columns multiplied by 1.15
  Window 3: concept drift, sign of torque_deviation_km2_km4 is flipped.
            This feature is the most important one for the model. The
            marginal distribution stays close to normal so PSI is mild but
            the relation between input and label is broken so F1 falls
            very hard.
  Window 4: combined extreme, sudden shift plus the concept break

For each window we log F1, mean PSI and per feature PSI as a time series
(step=i). We also save the drift mode of the window as a tag so the run
is readable in the UI.

PSI > 0.2 is the common warning level for input drift. Big F1 drops mean
the model is no longer doing its job. Together they cover both "the input
has shifted" and "the input to label relation is broken" cases.
"""
from __future__ import annotations

import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "lineprotect-monitoring"
MODEL_URI = "models:/lineprotect-anomaly-detector@production"
N_WINDOWS = 5
PSI_THRESHOLD = 0.2

logger = logging.getLogger("drift_monitor")
logging.basicConfig(level=logging.INFO, format="%(message)s")


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1D distributions."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    eps = 1e-6
    e_hist, _ = np.histogram(expected, bins=edges)
    a_hist, _ = np.histogram(actual, bins=edges)
    e_pct = e_hist / max(e_hist.sum(), 1) + eps
    a_pct = a_hist / max(a_hist.sum(), 1) + eps
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def inject_window_drift(window_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Return a copy of window_df with the drift for the given mode applied."""
    df = window_df.copy()
    current_torque_cols = [c for c in df.columns if "actual" in c]

    if mode == "clean":
        return df

    if mode == "gradual":
        # Linear ramp 1.0 to 1.10 on torque columns only.
        torque_cols = [c for c in current_torque_cols if "torque" in c]
        n = len(df)
        ramp = np.linspace(1.0, 1.10, n)
        for col in torque_cols:
            df[col] = df[col].values * ramp
        return df

    if mode == "sudden":
        # Step change. All current and torque columns are scaled by 1.15.
        df[current_torque_cols] = df[current_torque_cols] * 1.15
        return df

    if mode == "concept":
        # Flip the sign of the most important deviation feature. The
        # marginal distribution still looks similar (PSI may stay low) but
        # the feature to label relation is broken so F1 should fall.
        df["torque_deviation_km2_km4"] = -df["torque_deviation_km2_km4"]
        return df

    if mode == "combined":
        df[current_torque_cols] = df[current_torque_cols] * 1.15
        df["torque_deviation_km2_km4"] = -df["torque_deviation_km2_km4"]
        return df

    raise ValueError(f"unknown drift mode: {mode}")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    train = pd.read_parquet(ROOT / "data" / "train.parquet")
    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    train_features = train.drop(columns=["anomaly"])
    y_test = test.pop("anomaly")

    model = mlflow.pyfunc.load_model(MODEL_URI)
    window_indices = np.array_split(test.index, N_WINDOWS)
    drift_modes = ["clean", "gradual", "sudden", "concept", "combined"]
    drift_cols = list(train_features.columns)

    with mlflow.start_run(run_name="multi_modal_drift_monitoring") as run:
        mlflow.log_param("model_uri", MODEL_URI)
        mlflow.log_param("n_windows", N_WINDOWS)
        mlflow.log_param("drift_modes", ",".join(drift_modes))
        mlflow.log_param("psi_threshold", PSI_THRESHOLD)

        for i, (idx, mode) in enumerate(zip(window_indices, drift_modes)):
            window_X = inject_window_drift(test.loc[idx], mode)
            window_y = y_test.loc[idx]
            preds = model.predict(window_X)
            f1 = f1_score(window_y, preds, zero_division=0)

            psi_scores = {
                f"psi_{col}": psi(train_features[col].values, window_X[col].values)
                for col in drift_cols
            }
            mean_psi = float(np.mean(list(psi_scores.values())))

            mlflow.log_metric("f1", f1, step=i)
            mlflow.log_metric("mean_psi", mean_psi, step=i)
            mlflow.set_tag(f"window_{i}_mode", mode)
            for k, v in psi_scores.items():
                mlflow.log_metric(k, v, step=i)

            drift_flag = "DRIFT" if mean_psi > PSI_THRESHOLD else "ok"
            logger.info(
                f"window {i} [{mode:>8}]: f1={f1:.4f}  mean_psi={mean_psi:.4f}  [{drift_flag}]"
            )

        logger.info(f"\nrun_id={run.info.run_id}")


if __name__ == "__main__":
    main()
