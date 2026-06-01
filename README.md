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

### 4.5 Docker (self-contained deployment)
The repo ships a multi-stage [Dockerfile](Dockerfile) that bakes the entire pipeline (data prep → train → tune → register v1/v2 → drift monitoring) into the image at build time, so the production-aliased model is loadable as soon as the container starts.

```bash
docker compose up --build      # brings up serve on :5001 and UI on :5000
```
Then the same `curl http://localhost:5001/invocations -d @test_payload.json` works against the container. The serve service exposes `/ping` for healthchecks.

### 4.6 Tests
[pytest](mlops/tests/) covers the data-prep transforms, PSI drift function, drift-mode dispatcher, and full end-to-end pipeline:

```bash
.venv/bin/pip install -r mlops/requirements-dev.txt
.venv/bin/pytest mlops/tests -v                              # 14 unit tests (~2s)
RUN_PIPELINE_SMOKE=1 .venv/bin/pytest mlops/tests -v         # +6 e2e tests (~3min)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs unit tests, the pipeline smoke, and a Docker build-and-serve smoke on every push and PR.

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

### Hyperopt tuning (20 trials × 2 families, TPE)
The tuning script ([03_hyperopt_tuning.py](mlops/scripts/03_hyperopt_tuning.py)) runs separate 20-trial searches for RandomForest and GradientBoosting under two parent runs:

- **RandomForest** best: `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5` → **F1 = 0.9566**
- **GradientBoosting** best: tuned config → **F1 = 0.9610**

Each trial logs its fitted pipeline so the best of each family can be registered later without retraining.

### Model Registry: v1 → v2 lifecycle
[04_register_and_promote.py](mlops/scripts/04_register_and_promote.py) demonstrates a real promotion cycle:
1. **v1** — best hand-picked model (`gradient_boosting_deep`, F1=0.9596) is registered, aliased `staging` then `production`.
2. **v2** — best tuned model (GradientBoosting via Hyperopt, F1=0.9610) is registered, aliased `staging`.
3. **A/B comparison** — v2 beats v1 by +0.14 F1 points, so the `production` alias is atomically moved to v2 and v1 is tagged `demoted_from_production`. Audit tags (`source_phase`, `tuned_family`, `f1`, `lifecycle`, `promoted_over`) make the transition history queryable from the registry.

### Multi-modal drift monitoring
Test set split into 5 sequential windows; **each window injects a different drift mode** so the PSI vs F1 signals can be compared across drift types:

| Window | Mode       | Mean PSI | F1     | Verdict   |
|--------|------------|----------|--------|-----------|
| 0      | clean      | 0.020    | 0.9545 | ok        |
| 1      | gradual    | 0.138    | 0.9379 | ok        |
| 2      | sudden     | 4.002    | 0.7604 | **DRIFT** |
| 3      | concept    | 0.460    | 0.2766 | **DRIFT** |
| 4      | combined   | 4.312    | 0.2694 | **DRIFT** |

Drift modes implemented in [06_monitoring_drift.py](mlops/scripts/06_monitoring_drift.py):
- **gradual** — linear ramp 1.0 → 1.10 on torque columns across the window (slow calibration drift)
- **sudden** — step change: all current/torque columns × 1.15 (operating-point shift)
- **concept** — invert sign of `torque_deviation_km2_km4`, the most important feature (driver/sensor fault that breaks the input-output relationship)
- **combined** — sudden shift + concept break

The **concept drift window (3)** is pedagogically critical: PSI only reaches 0.46 (just above the 0.2 threshold) but F1 collapses to **0.28** — the canonical case where input-distribution monitoring alone would miss a catastrophic production failure. Together PSI + F1 cover both "input has shifted" and "input-output relationship has broken" failure modes.

---

## 6. Repository Layout
```
mlops-termproject/
├── .github/workflows/ci.yml          # unit tests + pipeline smoke + docker build
├── Dockerfile                        # multi-stage build that bakes the pipeline
├── docker-compose.yml                # serve (:5001) + UI (:5000)
├── pyproject.toml                    # pytest config
├── README.md
├── PROJECT_OVERVIEW.md
├── test_payload.json                 # Sample REST request body
└── mlops/
    ├── scripts/
    │   ├── 01_data_prep.py           # CSV -> labelled train/test parquet
    │   ├── 02_train_experiments.py   # 5 models, MLflow tracking
    │   ├── 03_hyperopt_tuning.py     # Hyperopt for RF + GB families
    │   ├── 04_register_and_promote.py  # v1 -> v2 lifecycle with A/B
    │   ├── 05_serve_predict.py       # Load production model and predict
    │   ├── 06_monitoring_drift.py    # Multi-modal PSI + F1 monitoring
    │   └── 07_feature_importance.py  # Permutation + native importance
    ├── tests/                        # pytest: 14 unit + 6 e2e smoke
    ├── data/                         # conveyor_data.csv + generated parquets
    ├── artifacts/                    # mlflow.db + mlruns/ + predictions
    ├── reports/
    │   ├── REPORT.md                 # Project report (deliverable)
    │   └── SLIDES.md                 # 8-min presentation outline
    ├── requirements.txt              # runtime deps (setuptools<81 pinned)
    ├── requirements-dev.txt          # runtime + pytest
    └── run_all.sh                    # one-shot pipeline runner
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
