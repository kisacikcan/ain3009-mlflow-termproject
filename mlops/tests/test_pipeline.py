"""End-to-end smoke test: runs the full pipeline and verifies registry + predictions.

This test is gated behind the RUN_PIPELINE_SMOKE env var because it takes ~1 minute
to execute (trains 5 models, 20 Hyperopt trials, drift monitoring). CI sets the var
on push to main; for fast local iteration, run only the unit tests by default.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "mlops" / "artifacts"
TRACKING_URI = f"sqlite:///{ARTIFACTS / 'mlflow.db'}"

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_PIPELINE_SMOKE"),
    reason="Set RUN_PIPELINE_SMOKE=1 to run end-to-end pipeline smoke test",
)


@pytest.fixture(scope="module")
def pipeline_run():
    """Run the full pipeline once and yield artifact paths."""
    result = subprocess.run(
        ["bash", str(ROOT / "mlops" / "run_all.sh")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.fail(f"Pipeline failed:\nSTDOUT: {result.stdout[-2000:]}\nSTDERR: {result.stderr[-2000:]}")
    return result


def test_pipeline_produces_train_test_parquets(pipeline_run):
    assert (ROOT / "mlops" / "data" / "train.parquet").exists()
    assert (ROOT / "mlops" / "data" / "test.parquet").exists()


def test_pipeline_creates_mlflow_db(pipeline_run):
    assert (ARTIFACTS / "mlflow.db").exists()
    assert (ARTIFACTS / "mlflow.db").stat().st_size > 100_000, "MLflow DB suspiciously small"


def test_pipeline_writes_predictions(pipeline_run):
    assert (ARTIFACTS / "predictions.parquet").exists()


def test_registered_model_is_loadable(pipeline_run):
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model("models:/conveyor-anomaly-detector@production")
    assert model is not None


def test_registered_model_can_predict(pipeline_run):
    import mlflow
    import pandas as pd

    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model("models:/conveyor-anomaly-detector@production")
    test_df = pd.read_parquet(ROOT / "mlops" / "data" / "test.parquet").drop(columns=["anomaly"])
    preds = model.predict(test_df.head(10))
    assert len(preds) == 10
    assert all(p in (0, 1) for p in preds)


def test_staging_and_production_aliases_exist(pipeline_run):
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    client = mlflow.MlflowClient()
    staging = client.get_model_version_by_alias("conveyor-anomaly-detector", "staging")
    production = client.get_model_version_by_alias("conveyor-anomaly-detector", "production")
    assert staging is not None
    assert production is not None
