"""Unit tests for synthetic anomaly injection and IQR labeling."""
from __future__ import annotations

import numpy as np


def test_iqr_labeling_marks_extreme_values(data_prep, synthetic_telemetry):
    df = synthetic_telemetry.copy()
    # Force one row to have an extreme deviation that any IQR rule must catch.
    df.loc[0, "torque_deviation_km1_km2"] = 1000.0
    flags = data_prep.label_iqr_outliers(df)
    assert flags.loc[0], "Extreme deviation row must be flagged by IQR rule"


def test_iqr_labeling_returns_boolean_series(data_prep, synthetic_telemetry):
    flags = data_prep.label_iqr_outliers(synthetic_telemetry)
    assert flags.dtype == bool
    assert len(flags) == len(synthetic_telemetry)


def test_injection_returns_consistent_mask(data_prep, synthetic_telemetry):
    df = synthetic_telemetry.copy()
    rng = np.random.default_rng(42)
    mask = data_prep.inject_anomalies(df, rng)

    expected_min = int(len(df) * data_prep.SPIKE_RATE)
    assert mask.sum() >= expected_min, "At least the spike-rate fraction must be injected"
    assert mask.sum() <= len(df) * 0.15, "Injection should stay under 15% of rows"


def test_injection_is_deterministic_with_seed(data_prep, synthetic_telemetry):
    df1 = synthetic_telemetry.copy()
    df2 = synthetic_telemetry.copy()
    mask1 = data_prep.inject_anomalies(df1, np.random.default_rng(42))
    mask2 = data_prep.inject_anomalies(df2, np.random.default_rng(42))
    assert mask1.equals(mask2), "Same seed must produce identical injection masks"


def test_recompute_deviations_keeps_physics_consistent(data_prep, synthetic_telemetry):
    df = synthetic_telemetry.copy()
    df["konveyor_km1_actual_torque"] = 100.0
    df["konveyor_km2_actual_torque"] = 60.0
    data_prep._recompute_deviations(df)
    assert (df["torque_deviation_km1_km2"] == 40.0).all()


def test_feature_columns_schema(data_prep):
    assert len(data_prep.RAW_SENSOR_COLS) == 8
    assert len(data_prep.DEVIATION_COLS) == 6
    assert len(data_prep.FEATURE_COLS) == 14
