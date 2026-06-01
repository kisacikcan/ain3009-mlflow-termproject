"""Feature importance analysis for the production model.

This script answers a finding raised by the drift monitoring run: even though
mean PSI jumped to 7+ on current/torque features, the F1 score stayed at 1.0.
Hypothesis: the production model relies almost entirely on the engineered
`torque_deviation_*` features, which were NOT scaled in the drift simulation.

We verify this two ways:
1. Native sklearn feature_importances_ from the GradientBoosting estimator.
2. Permutation importance on the held-out test set (model-agnostic, more robust).

Both are logged to MLflow as artifacts and metrics under the existing
experiment, so the result lives next to the runs it explains.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
EXPERIMENT = "conveyor-anomaly-detection"
MODEL_URI = "models:/conveyor-anomaly-detector@production"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    y_test = test.pop("anomaly")

    pyfunc = mlflow.pyfunc.load_model(MODEL_URI)
    # Reach into the underlying sklearn pipeline to get feature_importances_.
    sk_pipeline = pyfunc._model_impl.sklearn_model
    gb = sk_pipeline.named_steps["model"]

    native = pd.Series(gb.feature_importances_, index=test.columns).sort_values(ascending=False)

    # Permutation importance — model-agnostic, computed on the test set.
    perm = permutation_importance(sk_pipeline, test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    perm_series = pd.Series(perm.importances_mean, index=test.columns).sort_values(ascending=False)

    summary = pd.DataFrame({
        "native_importance": native,
        "permutation_importance": perm_series,
    })

    deviation_mask = summary.index.str.startswith("torque_deviation")
    deviation_share_native = float(summary.loc[deviation_mask, "native_importance"].sum())
    deviation_share_perm = float(summary.loc[deviation_mask, "permutation_importance"].sum() /
                                  summary["permutation_importance"].sum())

    print("\nFeature importance (sorted by native):")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nShare of importance held by torque_deviation_* features:")
    print(f"  native:      {deviation_share_native:.2%}")
    print(f"  permutation: {deviation_share_perm:.2%}")

    with mlflow.start_run(run_name="feature_importance_analysis") as run:
        mlflow.log_param("model_uri", MODEL_URI)
        mlflow.log_metric("deviation_share_native", deviation_share_native)
        mlflow.log_metric("deviation_share_permutation", deviation_share_perm)

        artifacts_dir = ROOT / "artifacts"
        csv_path = artifacts_dir / "feature_importance.csv"
        summary.to_csv(csv_path)
        mlflow.log_artifact(str(csv_path))

        fig, ax = plt.subplots(figsize=(9, 5))
        order = summary["native_importance"].sort_values(ascending=True).index
        colors = ["#d62728" if c.startswith("torque_deviation") else "#1f77b4" for c in order]
        ax.barh(order, summary.loc[order, "native_importance"], color=colors)
        ax.set_xlabel("Native GradientBoosting feature importance")
        ax.set_title("Red = torque_deviation_* (engineered) | Blue = raw current/torque")
        fig.tight_layout()
        plot_path = artifacts_dir / "feature_importance.png"
        fig.savefig(plot_path, dpi=120)
        mlflow.log_artifact(str(plot_path))
        plt.close(fig)

        print(f"\nrun_id={run.info.run_id}")
        print(f"wrote: {csv_path}\nwrote: {plot_path}")


if __name__ == "__main__":
    main()
