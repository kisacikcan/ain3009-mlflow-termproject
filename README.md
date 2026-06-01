# LineProtect: Conveyor Anomaly Detection with MLflow

**Course:** AIN-3009 Artificial Intelligence Engineering, Bahçeşehir University
**Topic:** Machine Learning Lifecycle Management with MLflow

LineProtect is a small MLOps system that covers the full machine learning lifecycle for an industrial conveyor anomaly detection problem. It uses MLflow for experiment tracking, model training, hyperparameter tuning, deployment, monitoring and the model registry.

---

## 1. Problem and Dataset

**Domain:** manufacturing. Industrial conveyor line monitoring.
**Goal:** detect bad operating conditions on a 4 motor conveyor system from current and torque sensor data.

**Dataset** ([mlops/data/conveyor_data.csv](mlops/data/conveyor_data.csv)):
- 11,944 raw rows of 1 minute sensor data from 4 conveyor motors (km1 to km4)
- 8 raw sensor features (current and torque per motor) plus 6 pre computed torque deviation features
- After we drop idle rows where all sensors are zero: **11,853 rows**

**Synthetic anomaly injection.** The raw data is too clean for a real ML problem. If we use only IQR labels, the model finds the answer directly inside the features. To make the task realistic, [01_data_prep.py](mlops/scripts/01_data_prep.py) injects three kinds of fake faults before labeling:

| Anomaly type | Rate | Failure it simulates |
|---|---|---|
| **Torque spikes** (one row, 1.8x to 2.5x jump on one motor) | 2% | Bearing seize or debris |
| **Drift windows** (30 row linear torque ramp up to 1.3x to 1.5x) | 3% | Wear or slow calibration error |
| **Correlation breaks** (swap torque values of two motors on one row) | 2% | Driver or sensor fault |

**Labeling.** `anomaly = (synthetic_injection) OR (IQR outlier)`. Because the injected rows are part of the ground truth, the labels are not directly inside the features. Final anomaly rate: **15.68%** (6.0% from injection plus the rest from IQR outliers).

---

## 2. Architecture

```
┌──────────────────────┐    ┌─────────────────────────────────────┐    ┌────────────────────────┐
│ conveyor_data.csv    │ -> │ mlops/scripts/                      │ -> │ MLflow Tracking Server │
│ (raw CAN telemetry)  │    │  01 data prep                       │    │ (SQLite + local FS)    │
└──────────────────────┘    │  02 train (5 models)                │    │  experiments           │
                            │  03 hyperopt tuning (40 trials)     │    │  params and metrics    │
                            │  04 register and promote (v1, v2)   │    │  artifacts (sklearn)   │
                            │  05 batch serve (registry load)     │    │  model registry        │
                            │  06 multi mode drift monitoring     │    └────────────────────────┘
                            │  07 feature importance              │
                            └─────────────────────────────────────┘
```

The MLflow tracking server uses a **SQLite backend** at [mlops/artifacts/mlflow.db](mlops/artifacts/mlflow.db) and stores artifacts on the local filesystem at [mlops/artifacts/mlruns/](mlops/artifacts/mlruns/).

---

## 3. Mapping to Assignment Objectives

| # | Objective                       | Where it lives                                                                                  |
|---|---------------------------------|-------------------------------------------------------------------------------------------------|
| 1 | Experiment Tracking             | [02_train_experiments.py](mlops/scripts/02_train_experiments.py). 5 runs with params, metrics and models |
| 2 | Model Training and Tuning       | RandomForest, GradientBoosting and LogisticRegression. Hyperopt TPE for two families            |
| 3 | Model Deployment                | [05_serve_predict.py](mlops/scripts/05_serve_predict.py) plus `mlflow models serve` REST endpoint |
| 4 | Performance Monitoring          | [06_monitoring_drift.py](mlops/scripts/06_monitoring_drift.py). PSI per feature and F1 over time |
| 5 | Model Registry                  | [04_register_and_promote.py](mlops/scripts/04_register_and_promote.py). Staging then production with v1 and v2 |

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
This runs data prep, then 5 training experiments, then 40 Hyperopt trials, then registry, then batch prediction, then drift monitoring, then feature importance. Total time is about 1 minute.

### 4.3 MLflow UI
```bash
MLFLOW_SERVER_ALLOWED_HOSTS='*' \
MLFLOW_SERVER_CORS_ALLOWED_ORIGINS='*' \
.venv/bin/mlflow ui \
  --backend-store-uri sqlite:///mlops/artifacts/mlflow.db \
  --host 0.0.0.0 --port 5000
```
Open `http://localhost:5000`. The two env vars are needed when running behind a proxy like a VSCode remote or an EC2 with a domain. MLflow 3.x has strict host and CORS checks by default. You will see two experiments:
- `lineprotect-detection`. Training runs plus Hyperopt trials (nested).
- `lineprotect-monitoring`. Drift monitoring run.

The **Models** tab shows the registered model `lineprotect-anomaly-detector` with version 1 and version 2. The `staging` and `production` aliases point to the current best version.

### 4.4 REST deployment (Objective 3, real time serving)
```bash
export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/mlops/artifacts/mlflow.db"
PATH="$(pwd)/.venv/bin:$PATH" .venv/bin/mlflow models serve \
  -m "models:/lineprotect-anomaly-detector@production" \
  --env-manager local \
  --host 0.0.0.0 --port 5001
```

Then POST predictions. A sample `test_payload.json` is included:
```bash
curl http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d @test_payload.json
# -> {"predictions": [0, 0, 0]}
```

### 4.5 Docker (self contained deployment)
The repo ships a multi stage [Dockerfile](Dockerfile) that runs the whole pipeline at build time (data prep, train, tune, register v1 and v2, drift monitoring). When the container starts, the production model is already on disk and ready to serve.

```bash
docker compose up --build      # serve on :5001 and UI on :5000
```
The same `curl http://localhost:5001/invocations -d @test_payload.json` works against the container. The serve service has a `/ping` healthcheck.

### 4.6 Tests
[pytest](mlops/tests/) covers the data prep transforms, the PSI drift function, the drift mode dispatcher and the full end to end pipeline:

```bash
.venv/bin/pip install -r mlops/requirements-dev.txt
.venv/bin/pytest mlops/tests -v                              # 14 unit tests, about 2s
RUN_PIPELINE_SMOKE=1 .venv/bin/pytest mlops/tests -v         # +6 e2e tests, about 3 min
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the unit tests, the pipeline smoke and a Docker build and serve smoke on every push and pull request.

---

## 5. Results

### Training experiments (5 runs)
| Model                       | F1     | ROC-AUC | Precision | Recall  | Notes                              |
|-----------------------------|--------|---------|-----------|---------|------------------------------------|
| gradient_boosting_deep      | 0.9596 | 0.9863  | 0.9971    | 0.9247  | **First production candidate (v1)**|
| random_forest_large         | 0.9524 | 0.9759  | 0.9942    | 0.9140  |                                    |
| gradient_boosting_shallow   | 0.9509 | 0.9793  | 0.9941    | 0.9113  |                                    |
| random_forest_small         | 0.8589 | 0.9750  | 1.0000    | 0.7527  |                                    |
| logistic_regression         | 0.1572 | 0.6368  | 0.9143    | 0.0860  | Linear baseline. Expected to fail  |

### Hyperopt tuning (20 trials x 2 families, TPE)
The tuning script ([03_hyperopt_tuning.py](mlops/scripts/03_hyperopt_tuning.py)) runs two separate 20 trial searches under two parent runs, one per family:

- **RandomForest** best: `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5`. **F1 = 0.9566**.
- **GradientBoosting** best: tuned config logged in the trial run. **F1 = 0.9610**.

Every trial saves its fitted pipeline so the best one of each family can be registered later without training again.

### Model Registry: v1 to v2 lifecycle
[04_register_and_promote.py](mlops/scripts/04_register_and_promote.py) shows a real promotion cycle:
1. **v1**: best hand picked model (`gradient_boosting_deep`, F1=0.9596) is registered. The `staging` and then the `production` alias point to it.
2. **v2**: best tuned model (GradientBoosting via Hyperopt, F1=0.9610) is registered. The `staging` alias points to it.
3. **A/B comparison**: v2 beats v1 by +0.14 F1 points. The `production` alias moves to v2 in one call. v1 gets `demoted_from_production`. Audit tags like `source_phase`, `tuned_family`, `f1`, `lifecycle` and `promoted_over` make the history readable from the registry.

### Multi mode drift monitoring
The test set is split into 5 windows in order. Each window injects a different kind of drift so we can compare PSI and F1 across drift types:

| Window | Mode       | Mean PSI | F1     | Verdict   |
|--------|------------|----------|--------|-----------|
| 0      | clean      | 0.020    | 0.9545 | ok        |
| 1      | gradual    | 0.138    | 0.9379 | ok        |
| 2      | sudden     | 4.002    | 0.7604 | **DRIFT** |
| 3      | concept    | 0.460    | 0.2766 | **DRIFT** |
| 4      | combined   | 4.312    | 0.2694 | **DRIFT** |

Drift modes are in [06_monitoring_drift.py](mlops/scripts/06_monitoring_drift.py):
- **gradual**: linear ramp 1.0 to 1.10 on torque columns across the window. Slow calibration drift.
- **sudden**: step change. All current and torque columns multiplied by 1.15. Operating point shift.
- **concept**: flip the sign of `torque_deviation_km2_km4`, the most important feature. Like a driver or sensor fault that breaks the input to output relation.
- **combined**: sudden shift plus concept break.

The **concept drift window (3)** is the most interesting one. PSI is only 0.46 (just over the 0.2 threshold) but F1 falls to **0.28**. This is the case where input only monitoring would miss a real production failure. PSI and F1 together cover both "the input has shifted" and "the input to label relation is broken".

---

## 6. Repository Layout
```
mlops-termproject/
├── .github/workflows/ci.yml          # unit tests, pipeline smoke, docker build
├── Dockerfile                        # multi stage build that runs the pipeline
├── docker-compose.yml                # serve (:5001) and UI (:5000)
├── pyproject.toml                    # pytest config
├── README.md
├── test_payload.json                 # sample REST request body
└── mlops/
    ├── scripts/
    │   ├── 01_data_prep.py           # CSV to labeled train and test parquet
    │   ├── 02_train_experiments.py   # 5 models with MLflow tracking
    │   ├── 03_hyperopt_tuning.py     # Hyperopt for RF and GB families
    │   ├── 04_register_and_promote.py  # v1 and v2 lifecycle with A/B
    │   ├── 05_serve_predict.py       # load production model and predict
    │   ├── 06_monitoring_drift.py    # multi mode PSI and F1 monitoring
    │   └── 07_feature_importance.py  # permutation and native importance
    ├── tests/                        # pytest: 14 unit and 6 e2e smoke
    ├── data/                         # conveyor_data.csv plus generated parquets
    ├── artifacts/                    # mlflow.db, mlruns and predictions
    ├── reports/
    │   ├── REPORT.md                 # project report (deliverable)
    │   └── SLIDES.md                 # 8 min presentation outline
    ├── requirements.txt              # runtime deps (setuptools<81 pinned)
    ├── requirements-dev.txt          # runtime plus pytest
    └── run_all.sh                    # one shot pipeline runner
```

---

## 7. Tools Used
- **MLflow 3.12** for tracking, registry and model serving
- **Hyperopt 0.2.7** for TPE based hyperparameter search
- **scikit-learn 1.8** for RandomForest, GradientBoosting and LogisticRegression
- **pandas** and **pyarrow** for data handling
- **SQLite** as the tracking backend

---

## 8. Author
Can Kısacık. AIN-3009 MLOps Term Project, May 2026.
