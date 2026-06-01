"""Simulate incoming production traffic and log multi-modal drift to MLflow.

Splits the held-out test set into five sequential "monitoring windows" to
emulate streaming traffic. Each window injects a different class of drift so
the PSI + F1 signals can be compared across drift modes:

  Window 0 — clean baseline (no injection)
  Window 1 — gradual drift: torque columns scaled by a linear ramp 1.0 -> 1.10
  Window 2 — sudden distribution shift: all current/torque columns x 1.15
  Window 3 — concept drift: invert sign of torque_deviation_km2_km4 (the
             single most important feature in the production model). Marginal
             distributions stay similar but the input-to-label relationship
             breaks, which PSI per feature may miss while F1 collapses.
  Window 4 — combined extreme drift: window-2 shift + window-3 concept break

Per window we log F1, mean PSI, and per-feature PSI as time-series (step=i),
plus the drift mode as a string tag so the run is interpretable from the UI.

The conventional PSI > 0.2 warning threshold flags input-distribution shifts;
F1 drops flag downstream prediction quality. Together they distinguish
"input has shifted" from "input-output relationship has broken".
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
EXPERIMENT = "conveyor-anomaly-monitoring"
MODEL_URI = "models:/conveyor-anomaly-detector@production"
N_WINDOWS = 5
PSI_THRESHOLD = 0.2

logger = logging.getLogger("drift_monitor")
logging.basicConfig(level=logging.INFO, format="%(message)s")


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


def inject_window_drift(window_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Return a copy of `window_df` with the drift pattern for `mode` applied."""
    df = window_df.copy()
    current_torque_cols = [c for c in df.columns if "actual" in c]

    if mode == "clean":
        return df

    if mode == "gradual":
        # Linear ramp 1.0 -> 1.10 across the window on torque columns only.
        torque_cols = [c for c in current_torque_cols if "torque" in c]
        n = len(df)
        ramp = np.linspace(1.0, 1.10, n)
        for col in torque_cols:
            df[col] = df[col].values * ramp
        return df

    if mode == "sudden":
        # Step change: every current/torque column scaled by 1.15x.
        df[current_torque_cols] = df[current_torque_cols] * 1.15
        return df

    if mode == "concept":
        # Invert the sign of the single most important deviation feature so
        # the marginal distribution looks similar (PSI may stay low) but the
        # feature-label relationship breaks (F1 collapses).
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
