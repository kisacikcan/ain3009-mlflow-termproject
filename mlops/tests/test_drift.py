"""Unit tests for the PSI metric and the drift mode dispatcher."""
from __future__ import annotations

import numpy as np


def test_psi_is_zero_for_identical_distributions(drift_module):
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 5000)
    score = drift_module.psi(sample, sample)
    assert score < 0.01, f"PSI on identical samples should be near 0 but got {score}"


def test_psi_detects_mean_shift(drift_module):
    rng = np.random.default_rng(0)
    expected = rng.normal(0, 1, 5000)
    actual = rng.normal(2, 1, 5000)  # mean shift of 2 sigma
    score = drift_module.psi(expected, actual)
    assert score > 0.2, f"Mean shifted distribution must trigger drift but got PSI={score}"


def test_psi_is_non_negative(drift_module):
    rng = np.random.default_rng(0)
    expected = rng.normal(0, 1, 1000)
    actual = rng.uniform(-3, 3, 1000)
    score = drift_module.psi(expected, actual)
    assert score >= 0, "PSI must be non negative by definition"


def test_psi_handles_degenerate_distribution(drift_module):
    expected = np.zeros(1000)
    actual = np.zeros(1000)
    # Should return 0 without crashing.
    score = drift_module.psi(expected, actual)
    assert score == 0.0


def test_drift_clean_mode_is_identity(drift_module, synthetic_telemetry):
    out = drift_module.inject_window_drift(synthetic_telemetry, "clean")
    assert out.equals(synthetic_telemetry), "clean mode must return the same frame"


def test_drift_sudden_scales_current_torque(drift_module, synthetic_telemetry):
    out = drift_module.inject_window_drift(synthetic_telemetry, "sudden")
    actual_cols = [c for c in synthetic_telemetry.columns if "actual" in c]
    for col in actual_cols:
        ratio = (out[col] / synthetic_telemetry[col]).mean()
        assert abs(ratio - 1.15) < 0.01, f"sudden drift should scale {col} by about 1.15x"


def test_drift_concept_inverts_target_feature(drift_module, synthetic_telemetry):
    out = drift_module.inject_window_drift(synthetic_telemetry, "concept")
    assert (out["torque_deviation_km2_km4"] == -synthetic_telemetry["torque_deviation_km2_km4"]).all()


def test_drift_unknown_mode_raises(drift_module, synthetic_telemetry):
    import pytest
    with pytest.raises(ValueError, match="unknown drift mode"):
        drift_module.inject_window_drift(synthetic_telemetry, "nonsense")
