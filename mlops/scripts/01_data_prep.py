"""Prepare the conveyor sensor data for training.

The raw data is very clean. If we use only the IQR rule for labels, the
model gets F1 close to 1.0. That is too easy and not realistic.

So we do this:
1. Read the raw CSV.
2. Remove idle rows where all sensors are zero.
3. Inject three kinds of fake anomalies that look like real industrial faults:
   torque spikes, slow drift windows and correlation breaks between motors.
4. Build the label as (injected) OR (IQR outlier).
5. Split into train and test parquet files.

Because the injected rows are part of the ground truth, the labels are not
directly inside the features. The ML task becomes a real problem.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "conveyor_data.csv"
OUT = ROOT / "data"

RANDOM_STATE = 42

RAW_SENSOR_COLS = [
    "konveyor_km1_actual_current", "konveyor_km1_actual_torque",
    "konveyor_km2_actual_current", "konveyor_km2_actual_torque",
    "konveyor_km3_actual_current", "konveyor_km3_actual_torque",
    "konveyor_km4_actual_current", "konveyor_km4_actual_torque",
]
DEVIATION_COLS = [
    "torque_deviation_km1_km2", "torque_deviation_km1_km3",
    "torque_deviation_km1_km4", "torque_deviation_km2_km3",
    "torque_deviation_km2_km4", "torque_deviation_km3_km4",
]
FEATURE_COLS = RAW_SENSOR_COLS + DEVIATION_COLS

SPIKE_RATE = 0.02
DRIFT_RATE = 0.03
CORR_BREAK_RATE = 0.02


def label_iqr_outliers(df: pd.DataFrame) -> pd.Series:
    flags = pd.Series(False, index=df.index)
    for col in DEVIATION_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flags |= (df[col] < lo) | (df[col] > hi)
    return flags


def _recompute_deviations(df: pd.DataFrame) -> None:
    """Recompute torque_deviation_* columns from the current torque values."""
    df["torque_deviation_km1_km2"] = df["konveyor_km1_actual_torque"] - df["konveyor_km2_actual_torque"]
    df["torque_deviation_km1_km3"] = df["konveyor_km1_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km1_km4"] = df["konveyor_km1_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km2_km3"] = df["konveyor_km2_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km2_km4"] = df["konveyor_km2_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km3_km4"] = df["konveyor_km3_actual_torque"] - df["konveyor_km4_actual_torque"]


def inject_anomalies(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Inject three kinds of fake anomalies. Returns a boolean mask of the
    injected rows. The input df is changed in place."""
    n = len(df)
    injected = pd.Series(False, index=df.index)
    motors = ["km1", "km2", "km3", "km4"]

    # 1) Torque spikes. One row, one motor, big torque jump.
    # This simulates a bearing problem or a piece of debris.
    n_spike = int(n * SPIKE_RATE)
    spike_idx = rng.choice(df.index, size=n_spike, replace=False)
    for idx in spike_idx:
        motor = rng.choice(motors)
        col = f"konveyor_{motor}_actual_torque"
        baseline = df[col].mean()
        df.at[idx, col] = baseline * float(rng.uniform(1.8, 2.5))
    injected.loc[spike_idx] = True

    # 2) Drift windows. A window of 30 rows where one motor slowly drifts.
    # The torque is multiplied by a linear ramp from 1.0 up to about 1.4.
    # This simulates wear or a slow calibration error.
    available = df.index[~injected]
    n_drift_windows = max(1, int(n * DRIFT_RATE / 30))
    window_len = 30
    for _ in range(n_drift_windows):
        start = int(rng.choice(available[:-window_len], size=1)[0])
        window = df.index[start:start + window_len]
        if injected.loc[window].any():
            continue
        motor = rng.choice(motors)
        col = f"konveyor_{motor}_actual_torque"
        ramp = np.linspace(1.0, float(rng.uniform(1.3, 1.5)), window_len)
        df.loc[window, col] = df.loc[window, col].values * ramp
        injected.loc[window] = True

    # 3) Correlation breaks. Swap the torque values of two motors on one row.
    # This simulates a driver fault or a sensor that is wired wrong.
    available = df.index[~injected]
    n_corr = int(n * CORR_BREAK_RATE)
    corr_idx = rng.choice(available, size=min(n_corr, len(available)), replace=False)
    for idx in corr_idx:
        m1, m2 = rng.choice(motors, size=2, replace=False)
        c1 = f"konveyor_{m1}_actual_torque"
        c2 = f"konveyor_{m2}_actual_torque"
        df.at[idx, c1], df.at[idx, c2] = df.at[idx, c2], df.at[idx, c1]
    injected.loc[corr_idx] = True

    return injected


def main() -> None:
    df = pd.read_csv(RAW, parse_dates=["date"])

    # Drop rows where all sensors read zero.
    nonzero = df[FEATURE_COLS].abs().sum(axis=1) > 0
    df = df.loc[nonzero].reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_STATE)
    injected = inject_anomalies(df, rng)
    _recompute_deviations(df)

    iqr_outliers = label_iqr_outliers(df)
    df["anomaly"] = (injected | iqr_outliers).astype(int)

    X = df[FEATURE_COLS]
    y = df["anomaly"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    train = X_train.assign(anomaly=y_train)
    test = X_test.assign(anomaly=y_test)

    train.to_parquet(OUT / "train.parquet", index=False)
    test.to_parquet(OUT / "test.parquet", index=False)

    print(f"rows={len(df)}")
    print(f"  injected_synthetic={injected.sum()} ({injected.mean():.2%})")
    print(f"  iqr_outliers={iqr_outliers.sum()} ({iqr_outliers.mean():.2%})")
    print(f"  overlap={(injected & iqr_outliers).sum()}")
    print(f"  total_anomaly_rate={y.mean():.2%}")
    print(f"train={len(train)}  test={len(test)}")


if __name__ == "__main__":
    main()
