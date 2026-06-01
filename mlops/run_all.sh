#!/usr/bin/env bash
# Full pipeline: data prep, train, tune, register, serve, drift, importance.
set -euo pipefail

cd "$(dirname "$0")/.."
# Use the venv python when it exists (local dev). Otherwise fall back to
# whatever python is on PATH (Docker, CI runners).
if [ -x ".venv/bin/python" ]; then
    PY=.venv/bin/python
else
    PY=$(command -v python3 || command -v python)
fi

$PY mlops/scripts/01_data_prep.py
$PY mlops/scripts/02_train_experiments.py
$PY mlops/scripts/03_hyperopt_tuning.py
$PY mlops/scripts/04_register_and_promote.py
$PY mlops/scripts/05_serve_predict.py
$PY mlops/scripts/06_monitoring_drift.py
$PY mlops/scripts/07_feature_importance.py

echo
echo "Done. Open the MLflow UI with:"
echo "  .venv/bin/mlflow ui --backend-store-uri sqlite:///mlops/artifacts/mlflow.db --port 5000"
