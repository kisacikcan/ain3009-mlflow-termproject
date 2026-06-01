"""Batch predict using the production-aliased model from the MLflow Registry.

Loads `models:/conveyor-anomaly-detector@production` via pyfunc, scores the
held-out test split, and writes predictions to disk. This is the offline
deployment scenario from the assignment brief.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}"
MODEL_URI = "models:/conveyor-anomaly-detector@production"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)

    test = pd.read_parquet(ROOT / "data" / "test.parquet")
    y_true = test.pop("anomaly")

    model = mlflow.pyfunc.load_model(MODEL_URI)
    preds = model.predict(test)

    out = test.assign(actual=y_true.values, predicted=preds)
    out_path = ROOT / "artifacts" / "predictions.parquet"
    out.to_parquet(out_path, index=False)

    correct = (out["actual"] == out["predicted"]).sum()
    print(f"loaded: {MODEL_URI}")
    print(f"scored {len(out)} rows  accuracy={correct/len(out):.4f}")
    print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()
