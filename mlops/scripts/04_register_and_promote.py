"""Register the best models and run a small lifecycle with two versions.

Stage 1 takes the best hand picked model (phase=hand_picked) and registers
it as v1. Both the staging and production aliases point to v1.

Stage 2 takes the best Hyperopt tuned model (phase=hyperopt_tuned) and
registers it as v2 with the staging alias. Then we compare v2 to v1 on F1.
If v2 is better, we move the production alias from v1 to v2 in one call.
We also write audit tags so the history of each version can be read from
the registry later.

This is close to how a real team handles model promotion. A new model
enters staging, is checked against the current production model and only
takes production if it is actually better.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "lineprotect-detection"
REGISTERED_NAME = "lineprotect-anomaly-detector"


def best_run_by_tag(client: MlflowClient, experiment_id: str, tag_value: str):
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.phase = '{tag_value}' and metrics.f1 > 0",
        order_by=["metrics.f1 DESC"],
        max_results=1,
    )
    return runs[0] if runs else None


def register_run(run, version_label: str) -> "mlflow.entities.model_registry.ModelVersion":
    run_id = run.info.run_id
    f1 = run.data.metrics["f1"]
    family = run.data.params.get("model_family") or run.data.tags.get("tuned_family", "unknown")
    print(f"\n[{version_label}] best run: id={run_id[:12]}  family={family}  f1={f1:.4f}")
    mv = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=REGISTERED_NAME)
    print(f"[{version_label}] registered as version {mv.version}")
    return mv


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)

    # Stage 1: register the best hand picked model as v1.
    handpicked_best = best_run_by_tag(client, exp.experiment_id, "hand_picked")
    if handpicked_best is None:
        raise SystemExit("no hand_picked runs found. run 02_train_experiments.py first")

    v1 = register_run(handpicked_best, "v1")
    client.set_registered_model_alias(REGISTERED_NAME, "staging", v1.version)
    print(f"[v1] alias 'staging' -> v{v1.version}")
    client.set_registered_model_alias(REGISTERED_NAME, "production", v1.version)
    print(f"[v1] alias 'production' -> v{v1.version}")
    v1_f1 = handpicked_best.data.metrics["f1"]
    client.set_model_version_tag(REGISTERED_NAME, v1.version, "source_phase", "hand_picked")
    client.set_model_version_tag(REGISTERED_NAME, v1.version, "f1", f"{v1_f1:.4f}")
    client.set_model_version_tag(REGISTERED_NAME, v1.version, "lifecycle", "initial_production")

    # Stage 2: register the best tuned model as v2 and compare to v1.
    tuned_best = best_run_by_tag(client, exp.experiment_id, "hyperopt_tuned")
    if tuned_best is None:
        print("\n[v2] no tuned runs found. skipping promotion step")
        return

    v2 = register_run(tuned_best, "v2")
    client.set_registered_model_alias(REGISTERED_NAME, "staging", v2.version)
    print(f"[v2] alias 'staging' -> v{v2.version}  (now in A/B comparison)")
    v2_f1 = tuned_best.data.metrics["f1"]
    v2_family = tuned_best.data.tags.get("tuned_family", "unknown")
    client.set_model_version_tag(REGISTERED_NAME, v2.version, "source_phase", "hyperopt_tuned")
    client.set_model_version_tag(REGISTERED_NAME, v2.version, "tuned_family", v2_family)
    client.set_model_version_tag(REGISTERED_NAME, v2.version, "f1", f"{v2_f1:.4f}")

    print(f"\nA/B comparison:")
    print(f"  v1 (production, hand_picked):  f1={v1_f1:.4f}")
    print(f"  v2 (staging, tuned {v2_family}): f1={v2_f1:.4f}")

    if v2_f1 > v1_f1:
        client.set_registered_model_alias(REGISTERED_NAME, "production", v2.version)
        client.set_model_version_tag(REGISTERED_NAME, v2.version, "lifecycle", "promoted_to_production")
        client.set_model_version_tag(REGISTERED_NAME, v1.version, "lifecycle", "demoted_from_production")
        client.set_model_version_tag(
            REGISTERED_NAME, v2.version, "promoted_over", f"v{v1.version} (f1={v1_f1:.4f})"
        )
        print(f"\nv2 wins by {(v2_f1 - v1_f1) * 100:+.2f} F1 points")
        print(f"  alias 'production' -> v{v2.version}  (v{v1.version} demoted)")
    else:
        client.set_model_version_tag(REGISTERED_NAME, v2.version, "lifecycle", "rejected_in_staging")
        client.set_model_version_tag(
            REGISTERED_NAME, v2.version, "rejected_against", f"v{v1.version} (f1={v1_f1:.4f})"
        )
        print(f"\nv2 does not beat v1 ({(v2_f1 - v1_f1) * 100:+.2f} F1)")
        print(f"  alias 'production' stays on v{v1.version}, v{v2.version} is rejected in staging")

    print("\nLoad the production model with:")
    print(f"  mlflow.pyfunc.load_model('models:/{REGISTERED_NAME}@production')")


if __name__ == "__main__":
    main()
