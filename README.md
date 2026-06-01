# MLOps Term Project — Conveyor Anomaly Detection with MLflow

**Course:** AIN-3009 Artificial Intelligence Engineering — Bahçeşehir University
**Topic:** Development and Evaluation of a Machine Learning Lifecycle Management System using MLflow

This project implements the complete ML lifecycle — experiment tracking, model training, hyperparameter tuning, deployment, monitoring, and model registry — for an industrial **conveyor-line anomaly detection** problem, using MLflow as the lifecycle-management backbone.

---

## 1. Problem & Dataset

**Domain:** Manufacturing — industrial conveyor line monitoring.
**Goal:** Detect anomalous operating conditions across a 4-motor conveyor system from real-time current and torque telemetry.

**Dataset** ([mlops/data/conveyor_data.csv](mlops/data/conveyor_data.csv)):
- 11,944 raw rows of 1-minute sampled telemetry from 4 conveyor motors (km1–km4)
- 8 raw sensor features (current + torque per motor) + 6 pre-computed torque-deviation features
- After dropping idle (all-zero) rows: **11,853 rows**

**Synthetic anomaly injection.** The raw telemetry is too clean for a meaningful ML benchmark (every IQR-labelled anomaly is trivially recoverable from the deviation features themselves). To produce a realistic problem, [01_data_prep.py](mlops/scripts/01_data_prep.py) injects three classes of synthetic faults that mimic real industrial failure modes before labelling:

| Anomaly type | ~Rate | Failure mode it simulates |
|---|---|---|
| Torque **spikes** (single-row 1.8–2.5× jumps on one motor) | 2% | Bearing seize, debris ingestion |
| **Drift** windows (30-row linear torque ramp up to 1.3–1.5×) | 3% | Wear, slow calibration drift |
| **Correlation breaks** (swap torque of two motors on one row) | 2% | Driver/sensor fault |

**Labelling.** `anomaly = (synthetic_injection) OR (IQR outlier)` — the injected rows are part of the ground truth, so labels are no longer trivially recoverable from features. Final anomaly rate: **15.68%** (6.0% pure injection + the remainder from IQR outliers).

---

## 2. Architecture

```
┌──────────────────────┐    ┌─────────────────────────────────────┐    ┌────────────────────────┐
│ conveyor_data.csv    │ -> │ mlops/scripts/                      │ -> │ MLflow Tracking Server │
│ (raw CAN telemetry)  │    │  01 data prep                       │    │ (SQLite + local FS)    │
└──────────────────────┘    │  02 train (5 models)                │    │  - experiments         │
                            │  03 hyperopt tuning (20 trials)     │    │  - params / metrics    │
                            │  04 register + promote (Production) │    │  - artifacts (sklearn) │
                            │  05 batch serve (registry load)     │    │  - model registry      │
                            │  06 drift monitoring (PSI per win.) │    └────────────────────────┘
                            └─────────────────────────────────────┘
```

The MLflow tracking server uses a **SQLite backend** at [mlops/artifacts/mlflow.db](mlops/artifacts/mlflow.db) and local filesystem artifact store at [mlops/artifacts/mlruns/](mlops/artifacts/mlruns/).

---

## 3. Mapping to Assignment Objectives

| # | Objective                       | Implementation                                                                                  |
|---|---------------------------------|-------------------------------------------------------------------------------------------------|
| 1 | Experiment Tracking             | [02_train_experiments.py](mlops/scripts/02_train_experiments.py) — 5 runs, params/metrics/model |
| 2 | Model Training and Tuning       | RandomForest, GradientBoosting, LogisticRegression variants + Hyperopt TPE                      |
| 3 | Model Deployment                | [05_serve_predict.py](mlops/scripts/05_serve_predict.py) + `mlflow models serve` REST endpoint  |
| 4 | Performance Monitoring          | [06_monitoring_drift.py](mlops/scripts/06_monitoring_drift.py) — PSI per feature, F1 over time  |
| 5 | Model Registry                  | [04_register_and_promote.py](mlops/scripts/04_register_and_promote.py) — Staging → Production    |

---

## 4. How to Run

### 4.1 Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r mlops/requirements.txt
```

### 4.2 Full pipeline (one command)
```bash
bash mlops/run_all.sh
```
This sequentially runs data prep → 5 training experiments → 20-trial Hyperopt tuning → registry registration → batch prediction → drift monitoring. Total runtime: ~1 minute.

### 4.3 MLflow UI
```bash
MLFLOW_SERVER_ALLOWED_HOSTS='*' \
MLFLOW_SERVER_CORS_ALLOWED_ORIGINS='*' \
.venv/bin/mlflow ui \
  --backend-store-uri sqlite:///mlops/artifacts/mlflow.db \
  --host 0.0.0.0 --port 5000
```
Open `http://localhost:5000`. The two env vars are required when running behind a reverse proxy (e.g. VSCode remote / EC2 with a domain) — MLflow 3.x ships with strict host/CORS checks enabled by default. You will see two experiments:
- `conveyor-anomaly-detection` — training runs + Hyperopt trials (nested)
- `conveyor-anomaly-monitoring` — drift monitoring run

The **Models** tab shows the registered model `conveyor-anomaly-detector` with version 1 aliased as both `staging` and `production`.

### 4.4 REST deployment (Objective 3 — real-time serving)
```bash
export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/mlops/artifacts/mlflow.db"
PATH="$(pwd)/.venv/bin:$PATH" .venv/bin/mlflow models serve \
  -m "models:/conveyor-anomaly-detector@production" \
  --env-manager local \
  --host 0.0.0.0 --port 5001
```

Then POST predictions (a sample `test_payload.json` is included):
```bash
curl http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d @test_payload.json
# -> {"predictions": [0, 0, 0]}
```

---

## 5. Results

### Training experiments (5 runs)
| Model                       | F1     | ROC-AUC | Precision | Recall  | Notes                              |
|-----------------------------|--------|---------|-----------|---------|------------------------------------|
| gradient_boosting_deep      | 0.9596 | 0.9863  | 0.9971    | 0.9247  | **Selected for production**        |
| random_forest_large         | 0.9524 | 0.9759  | 0.9942    | 0.9140  |                                    |
| gradient_boosting_shallow   | 0.9509 | 0.9793  | 0.9941    | 0.9113  |                                    |
| random_forest_small         | 0.8589 | 0.9750  | 1.0000    | 0.7527  |                                    |
| logistic_regression         | 0.1572 | 0.6368  | 0.9143    | 0.0860  | Linear baseline — expected to fail |

### Hyperopt tuning (20 trials, TPE)
Best RandomForest configuration: `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5` — F1 = 0.9566. The tuned RandomForest matches but does not exceed the hand-picked GradientBoosting baseline, suggesting model-family choice dominates over hyperparameter tuning on this problem.

### Drift monitoring simulation
Test set split into 5 sequential windows; windows 3–5 have synthetic +15% scaling on current/torque features.

| Window | Mean PSI | F1     | Drift |
|--------|----------|--------|-------|
| 0      | 0.019    | 0.9545 | ok    |
| 1      | 0.018    | 0.9362 | ok    |
| 2      | 0.340    | 0.8457 | DRIFT |
| 3      | 7.010    | 0.7264 | DRIFT |
| 4      | 6.843    | 0.6667 | DRIFT |

PSI > 0.2 is the conventional drift-warning threshold. The monitoring run cleanly detects the synthetic drift starting from window 2, and **F1 also degrades** from 0.93 to 0.67 across the drifted windows — a 30-point drop that would be impossible to ignore in production. According to [07_feature_importance.py](mlops/scripts/07_feature_importance.py), `torque_deviation_*` features still carry **88.95%** of the permutation importance, but the raw current/torque features now contribute ~11% (versus ~0% before injection), which is why scaling them visibly hurts F1.

---

## 6. Repository Layout
```
mlops-termproject/
├── mlops/
│   ├── scripts/
│   │   ├── 01_data_prep.py           # CSV -> labelled train/test parquet
│   │   ├── 02_train_experiments.py   # 5 models, MLflow tracking
│   │   ├── 03_hyperopt_tuning.py     # Hyperopt + MLflow nested runs
│   │   ├── 04_register_and_promote.py  # Model Registry + alias
│   │   ├── 05_serve_predict.py       # Load production model and predict
│   │   └── 06_monitoring_drift.py    # PSI drift + F1 per window
│   ├── data/                         # conveyor_data.csv + train/test parquet
│   ├── artifacts/                    # mlflow.db + mlruns/ + predictions.parquet
│   ├── reports/REPORT.md             # Project report
│   ├── requirements.txt
│   └── run_all.sh
├── test_payload.json                 # Sample REST request body
├── requirements.txt -> mlops/requirements.txt
└── README.md
```

---

## 7. Tools Used
- **MLflow 3.12** — tracking, registry, model serving
- **Hyperopt 0.2.7** — TPE-based hyperparameter optimisation
- **scikit-learn 1.8** — RandomForest, GradientBoosting, LogisticRegression
- **pandas / pyarrow** — data handling
- **SQLite** — tracking backend

---

## 8. Author
Can Kısacık — AIN-3009 MLOps Term Project, May 2026.
