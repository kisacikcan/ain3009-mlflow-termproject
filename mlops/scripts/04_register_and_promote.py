"""Register the best run from the experiment and promote it to Production.

Selects the run with the highest test-set F1 across all runs in the experiment,
registers it in the MLflow Model Registry, transitions the version through
Staging, and finally promotes it to Production using model-version aliases.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "conveyor-anomaly-detection"
REGISTERED_NAME = "conveyor-anomaly-detector"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="metrics.f1 > 0",
        order_by=["metrics.f1 DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("no runs with f1 metric found")

    best = runs[0]
    run_id = best.info.run_id
    f1 = best.data.metrics["f1"]
    family = best.data.params.get("model_family", "unknown")
    print(f"best run: id={run_id}  family={family}  f1={f1:.4f}")

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_NAME)
    print(f"registered: name={mv.name}  version={mv.version}")

    # Staging -> Production transition via aliases (modern MLflow API).
    client.set_registered_model_alias(REGISTERED_NAME, "staging", mv.version)
    print(f"alias 'staging' -> v{mv.version}")

    client.set_registered_model_alias(REGISTERED_NAME, "production", mv.version)
    print(f"alias 'production' -> v{mv.version}")

    client.set_model_version_tag(REGISTERED_NAME, mv.version, "promoted_from", "staging")
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "f1", f"{f1:.4f}")

    print("\nLoad in production with:")
    print(f"  mlflow.pyfunc.load_model('models:/{REGISTERED_NAME}@production')")


if __name__ == "__main__":
    main()
