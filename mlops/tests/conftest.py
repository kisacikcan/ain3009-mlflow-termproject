"""Pytest fixtures and helpers for loading numbered script files as modules."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
DATA = Path(__file__).resolve().parents[1] / "data"


def load_script(filename: str) -> ModuleType:
    """Load a numbered script (e.g. '01_data_prep.py') as an importable module."""
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def data_prep():
    return load_script("01_data_prep.py")


@pytest.fixture(scope="session")
def drift_module():
    return load_script("06_monitoring_drift.py")


@pytest.fixture
def synthetic_telemetry() -> pd.DataFrame:
    """Small in-memory dataframe with the same schema as conveyor_data.csv."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({
        "konveyor_km1_actual_current": rng.normal(10, 1, n),
        "konveyor_km1_actual_torque": rng.normal(50, 2, n),
        "konveyor_km2_actual_current": rng.normal(10, 1, n),
        "konveyor_km2_actual_torque": rng.normal(50, 2, n),
        "konveyor_km3_actual_current": rng.normal(10, 1, n),
        "konveyor_km3_actual_torque": rng.normal(50, 2, n),
        "konveyor_km4_actual_current": rng.normal(10, 1, n),
        "konveyor_km4_actual_torque": rng.normal(50, 2, n),
    })
    df["torque_deviation_km1_km2"] = df["konveyor_km1_actual_torque"] - df["konveyor_km2_actual_torque"]
    df["torque_deviation_km1_km3"] = df["konveyor_km1_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km1_km4"] = df["konveyor_km1_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km2_km3"] = df["konveyor_km2_actual_torque"] - df["konveyor_km3_actual_torque"]
    df["torque_deviation_km2_km4"] = df["konveyor_km2_actual_torque"] - df["konveyor_km4_actual_torque"]
    df["torque_deviation_km3_km4"] = df["konveyor_km3_actual_torque"] - df["konveyor_km4_actual_torque"]
    return df
