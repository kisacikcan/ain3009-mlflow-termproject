"""Prepare conveyor sensor data for anomaly detection training.

The raw telemetry is too clean — running anomaly detection directly on the
IQR labels yields ~F1=1.0, which makes the assignment trivial and inflates
metrics in a way that doesn't reflect real ML difficulty. To produce a more
realistic problem, this script:

1. Reads the raw CAN-bus-style telemetry.
2. Drops idle (all-zero) rows.
3. Injects three classes of synthetic anomalies that mimic real industrial
   failure modes: torque spikes, slow sensor drift, and correlation breaks
   between paired motors.
4. Derives the binary label as `(synthetic_injection) OR (IQR outlier)`.
5. Stratified-splits into train/test parquet files.

The injection mask is part of the ground truth — we do not rely on IQR alone
to define anomalies, so the labels are no longer trivially recoverable from
the features and the ML task becomes non-trivial.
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
    """Keep torque_deviation_* consistent with the (possibly modified) torque columns."""
    df["torque_deviation_km1_km2"] = df["konveyor_km1_actual_torque"] - df["konveyor_km2_actual_torque"]
    df["torque_deviation_km1_km3"] = df["konveyor_km1_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km1_km4"] = df["konveyor_km1_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km2_km3"] = df["konveyor_km2_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km2_km4"] = df["konveyor_km2_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km3_km4"] = df["konveyor_km3_actual_torque"] - df["konveyor_km4_actual_torque"]


def inject_anomalies(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Inject three classes of synthetic anomalies. Returns a boolean mask
    of injected rows. Modifies `df` in place."""
    n = len(df)
    injected = pd.Series(False, index=df.index)
    motors = ["km1", "km2", "km3", "km4"]

    # 1) Torque spikes — single-row torque jumps on one motor (bearing seize, debris).
    n_spike = int(n * SPIKE_RATE)
    spike_idx = rng.choice(df.index, size=n_spike, replace=False)
    for idx in spike_idx:
        motor = rng.choice(motors)
        col = f"konveyor_{motor}_actual_torque"
        baseline = df[col].mean()
        # Spike multiplies torque by 1.8x-2.5x — well above any normal operating range.
        df.at[idx, col] = baseline * float(rng.uniform(1.8, 2.5))
    injected.loc[spike_idx] = True

    # 2) Drift anomalies — sliding windows where one motor slowly drifts off-spec
    #    (wear, calibration drift). Within each window, torque is multiplied by a
    #    factor that ramps linearly from 1.0 -> 1.4.
    available = df.index[~injected]
    n_drift_windows = max(1, int(n * DRIFT_RATE / 30))
    window_len = 30
    for _ in range(n_drift_windows):
        start = int(rng.choice(available[:-window_len], size=1)[0])
        window = df.index[start:start + window_len]
        # Skip if any of these rows are already injected.
        if injected.loc[window].any():
            continue
        motor = rng.choice(motors)
        col = f"konveyor_{motor}_actual_torque"
        ramp = np.linspace(1.0, float(rng.uniform(1.3, 1.5)), window_len)
        df.loc[window, col] = df.loc[window, col].values * ramp
        injected.loc[window] = True

    # 3) Correlation breaks — invert the relationship between a motor pair
    #    on a single row (driver/sensor fault). We swap the torque values of
    #    two random motors.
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

    # Drop idle rows where all sensors read zero.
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
