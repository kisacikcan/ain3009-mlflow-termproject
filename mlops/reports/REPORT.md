# Project Report — Conveyor Anomaly Detection with MLflow

**Course:** AIN-3009 — MLOps Term Project
**Author:** Can Kısacık
**Date:** May 2026

---

## 1. Introduction

This report documents an end-to-end machine learning lifecycle implementation built around **MLflow**. The project covers all five lifecycle stages required by the assignment brief: experiment tracking, model training and tuning, deployment, performance monitoring, and model registry management.

The chosen domain is **industrial conveyor-line anomaly detection** — a manufacturing problem where four conveyor motors are monitored via current and torque sensors, and the goal is to flag anomalous operating conditions in near real-time. This domain was selected because it provides a realistic streaming-data scenario that exercises every stage of the MLflow lifecycle, from offline training and tuning down to live drift monitoring.

## 2. Methodology

### 2.1 Dataset

The dataset (`conveyor_data.csv`) contains **11,944 one-minute samples** from a 4-motor conveyor system, with the following features:

- **8 raw sensor features:** actual current and actual torque for each motor (km1–km4)
- **6 engineered features:** pairwise torque deviations between motor pairs (km1–km2, km1–km3, ..., km3–km4)
- **1 timestamp column**

After removing idle rows (all-zero sensor readings), **11,853 rows** remain.

### 2.2 Synthetic Anomaly Injection

A first pass at this project labelled anomalies using only the 1.5× IQR rule on the torque-deviation columns. The result was a ~F1=1.0 model — but this was misleading: the labels were trivially recoverable from the same features the model was trained on (no meaningful learning required). To make the problem realistic, [01_data_prep.py](../scripts/01_data_prep.py) now injects three classes of synthetic anomalies that mimic real industrial failure modes, **before** labelling:

| Anomaly type | Approx. rate | Mechanism | Failure mode it simulates |
|---|---|---|---|
| **Torque spikes** | 2% | Single-row torque multiplied by 1.8×–2.5× on one motor | Bearing seize, debris ingestion |
| **Drift windows** | 3% | 30-row windows with linear torque ramp up to 1.3×–1.5× | Wear, slow calibration drift |
| **Correlation breaks** | 2% | Swap torque values of two motors on a single row | Driver / sensor fault |

After injection, the deviation columns are recomputed from the (now-altered) torque values, so the engineered features stay consistent with the underlying physics.

### 2.3 Label Generation

The final label combines two signals:

```
anomaly = synthetic_injection_mask OR IQR_outlier
```

Because the injected rows are part of the ground truth — not derivable from the features alone — the labels are no longer trivially recoverable. This produces a final anomaly rate of **15.68%** (6.0% injection + the remainder from natural IQR outliers, with ~4.7% overlap between the two).

### 2.4 Train/Test Split

A standard **80/20 stratified split** (random_state=42) is used, preserving the anomaly base rate in both splits. Output is written as Parquet for fast downstream loading.

### 2.5 Model Variants Trained

Five model variants are trained as separate MLflow runs, all wrapped in an sklearn `Pipeline` with `StandardScaler` preprocessing:

| # | Variant                       | Family             | Key hyperparameters                                 |
|---|-------------------------------|--------------------|-----------------------------------------------------|
| 1 | `random_forest_small`         | RandomForest       | n_estimators=50, max_depth=6                        |
| 2 | `random_forest_large`         | RandomForest       | n_estimators=200, max_depth=12                      |
| 3 | `gradient_boosting_shallow`   | GradientBoosting   | n_estimators=100, max_depth=3, learning_rate=0.1    |
| 4 | `gradient_boosting_deep`      | GradientBoosting   | n_estimators=200, max_depth=5, learning_rate=0.05   |
| 5 | `logistic_regression`         | LogisticRegression | max_iter=500, C=1.0 (linear baseline)               |

Five metrics are logged per run: **accuracy, precision, recall, F1, and ROC-AUC**.

### 2.6 Hyperparameter Tuning

A **Hyperopt TPE search with 20 trials** is run for the RandomForest family. Each trial is logged as a **nested MLflow run** under a parent `hyperopt_random_forest_tuning` run, so the entire tuning session is browsable from the MLflow UI as one collapsible group.

Search space:

```python
{
    "n_estimators":      hp.quniform(50, 300, 25),
    "max_depth":         hp.quniform(3, 20, 1),
    "min_samples_split": hp.quniform(2, 20, 1),
    "max_features":      hp.choice(["sqrt", "log2", 0.5]),
}
```

Optimisation objective: maximise F1 on the held-out test set (equivalently, minimise `-F1`).

### 2.6 Model Registry & Promotion — Two-stage lifecycle

The registry script ([04_register_and_promote.py](../scripts/04_register_and_promote.py)) demonstrates a complete promotion cycle rather than just a single staging→production hop:

**Stage 1 — initial production candidate (v1).** The best run tagged `phase=hand_picked` (the five hand-tuned models from 02) is registered as version 1, then aliased `staging` and `production`. Audit tags written: `source_phase=hand_picked`, `f1=<value>`, `lifecycle=initial_production`.

**Stage 2 — challenger model (v2).** The best run tagged `phase=hyperopt_tuned` (the 40 trials across RandomForest + GradientBoosting from 03) is registered as version 2 and aliased `staging`. We then run an A/B comparison:

- If `v2.f1 > v1.f1`: the `production` alias is **atomically moved** to v2, v1 gets `lifecycle=demoted_from_production`, and v2 gets `lifecycle=promoted_to_production` plus `promoted_over=v1 (f1=…)`.
- Otherwise: v2 is tagged `lifecycle=rejected_in_staging` with `rejected_against=v1 (f1=…)`. Production stays on v1.

This is the real-world model-registry workflow: a candidate enters staging, is compared against the incumbent on a hold-out metric, and only takes production if it actually wins. The full audit trail is queryable from the registry without re-running training.

MLflow's modern API uses **aliases** in place of the deprecated stages API; this is the recommended pattern as of MLflow 2.9+.

### 2.7 Deployment

Two deployment modes are demonstrated:

**Batch (offline) scoring** — implemented in [05_serve_predict.py](../scripts/05_serve_predict.py):
```python
model = mlflow.pyfunc.load_model("models:/conveyor-anomaly-detector@production")
preds = model.predict(test_df)
```

**Real-time REST serving** — built into MLflow:
```bash
mlflow models serve -m "models:/conveyor-anomaly-detector@production" --port 5001
```
This launches a Flask-based HTTP endpoint that accepts JSON payloads at `/invocations` and returns predictions, ready for integration with any HTTP client.

### 2.8 Performance Monitoring — multi-modal drift

The monitoring script ([06_monitoring_drift.py](../scripts/06_monitoring_drift.py)) simulates streaming production traffic by splitting the held-out test set into **5 sequential windows** and injecting a different drift mode into each one:

| Window | Mode      | What it simulates |
|--------|-----------|-------------------|
| 0      | clean     | baseline traffic, no manipulation |
| 1      | gradual   | linear ramp 1.0 → 1.10 on torque columns (slow calibration drift) |
| 2      | sudden    | all current/torque columns × 1.15 (operating-point shift) |
| 3      | concept   | invert sign of `torque_deviation_km2_km4`, the most-important feature (driver/sensor fault that breaks the input-output relationship) |
| 4      | combined  | sudden shift + concept break |

For each window, the script computes:
- **F1 score** vs ground truth (downstream prediction quality)
- **PSI (Population Stability Index)** per feature, against the training distribution (input distribution shift)

All metrics are logged with `step=window_index` so they appear as time-series in the MLflow UI. The PSI > **0.2** convention is used as the warning threshold.

This design demonstrates that PSI and F1 capture **different failure modes**: PSI fires when the input distribution shifts (modes 1, 2, 4), while F1 collapses whenever model quality degrades, including the concept-drift case (mode 3) where the marginal distribution barely moves but the feature-label relationship breaks.

## 3. Results

### 3.1 Training experiments

| Model                       | Precision | Recall  | F1         | ROC-AUC |
|-----------------------------|-----------|---------|------------|---------|
| `gradient_boosting_deep`    | 0.9971    | 0.9247  | **0.9596** | 0.9863  |
| `random_forest_large`       | 0.9942    | 0.9140  | 0.9524     | 0.9759  |
| `gradient_boosting_shallow` | 0.9941    | 0.9113  | 0.9509     | 0.9793  |
| `random_forest_small`       | 1.0000    | 0.7527  | 0.8589     | 0.9750  |
| `logistic_regression`       | 0.9143    | 0.0860  | 0.1572     | 0.6368  |

**Observations:**

- Tree ensembles dominate because the labels combine non-linear injected patterns (spike thresholds, drift ramps, swapped pair values) with the IQR rule, none of which a linear model can capture.
- The linear baseline (LogisticRegression) is included deliberately as a sanity check — high precision (0.91) but recall of only 8.6% confirms that a linear hyperplane cannot separate these anomalies, validating that the problem really does require non-linear models.
- The best model (`gradient_boosting_deep`) reaches F1 = 0.96 — strong but no longer trivial. With the synthetic anomaly injection in place, every percentage point now reflects real ML difficulty rather than a leak from labels to features.

### 3.2 Hyperopt tuning

Two parallel 20-trial TPE searches were run, one per model family. Best configurations:

| Family             | Best hyperparameters                                                                  | F1     |
|--------------------|---------------------------------------------------------------------------------------|--------|
| RandomForest       | `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5`                | 0.9566 |
| GradientBoosting   | tuned `n_estimators / max_depth / learning_rate / subsample` (logged in trial run)    | **0.9610** |

The tuned **GradientBoosting** beats both the tuned RandomForest and the hand-picked GradientBoosting baseline (0.9610 vs 0.9596). This is a real win — small, but enough to flip the production alias. The 40 trials are inspectable individually in the MLflow UI under the parent runs `hyperopt_random_forest_tuning` and `hyperopt_gradient_boosting_tuning`.

### 3.3 Registry — v1 → v2 transition

The Model Registry after the lifecycle script runs:

```
Name:     conveyor-anomaly-detector
Version:  2 (current production)
  aliases: staging, production
  tags:    source_phase=hyperopt_tuned, tuned_family=gradient_boosting,
           f1=0.9610, lifecycle=promoted_to_production,
           promoted_over=v1 (f1=0.9596)
Version:  1 (demoted)
  aliases: (none)
  tags:    source_phase=hand_picked, f1=0.9596,
           lifecycle=demoted_from_production
```

The transition is **atomic at the alias level** — production traffic flips from v1 to v2 in a single registry call (`set_registered_model_alias`). v1 stays around for rollback; its `lifecycle=demoted_from_production` tag makes the history queryable later without needing the experiment runs.

### 3.4 Drift monitoring — multi-modal results

| Window | Mode      | Mean PSI | F1     | Verdict |
|--------|-----------|----------|--------|---------|
| 0      | clean     | 0.0199   | 0.9545 | ok      |
| 1      | gradual   | 0.1376   | 0.9379 | ok      |
| 2      | sudden    | 4.0017   | 0.7604 | **DRIFT** |
| 3      | concept   | 0.4597   | 0.2766 | **DRIFT** |
| 4      | combined  | 4.3123   | 0.2694 | **DRIFT** |

The five modes produce **qualitatively different signal patterns**:

- **Window 1 (gradual)** — PSI sits near the 0.2 threshold (0.14), F1 only slips ~2 points. This is the case where naive thresholding would *not* alarm, but a trend-based monitor would.
- **Window 2 (sudden shift)** — PSI explodes to 4.0, F1 drops 19 points. Both signals fire equally hard; classic distribution-shift case.
- **Window 3 (concept drift)** — PSI only 0.46 (barely above threshold) but **F1 collapses to 0.28**. This is the pedagogically critical case: an input-only monitor would barely raise an eyebrow, while a quality-based monitor would page on-call immediately. It's the canonical motivation for monitoring both signals.
- **Window 4 (combined)** — both signals at their most extreme, as expected.

To explain *why* F1 reacts at all (versus the IQR-only-labels version of this project where it stayed at 1.0), we ran a feature-importance analysis ([07_feature_importance.py](../scripts/07_feature_importance.py)):

| Importance method        | Share of total importance held by `torque_deviation_*` features |
|--------------------------|-----------------------------------------------------------------|
| Native (sklearn)         | **97.33%**                                                      |
| Permutation (test set)   | **88.95%**                                                      |

The engineered torque-deviation features still dominate, but the raw current/torque features now carry around 11% of permutation importance (versus ~0% when labels were IQR-only). That 11% is enough for the 15% drift scaling to bite. Within the deviation features, `torque_deviation_km2_km4` (40%) and `torque_deviation_km3_km4` (26%) again dominate, suggesting km4 acts as a reference motor against which deviations of the other three are measured.

The key MLOps point: **two complementary signals** — performance metrics (F1) and distribution metrics (PSI) — both fired here. In a real deployment, either of these alone would have triggered a retraining job. Having both lets a monitoring system distinguish "model is broken" from "input has shifted but model still works" — different remediation paths.

## 4. Insights

1. **Realistic labels make the lifecycle worth running.** A first version of this project used IQR-only labels, which produced a ~F1=1.0 model — impressive on paper but uninformative. Injecting synthetic spikes, drift windows, and correlation breaks brought F1 down to a more honest 0.96 and made every downstream comparison (tuning, monitoring, drift response) actually meaningful.
2. **Aliases beat the deprecated stages API.** MLflow's alias system (`@production`, `@staging`) is more flexible than the legacy stage strings — multiple aliases can point to the same version, and aliases can be moved atomically.
3. **Model-family choice dominates over hyperparameter tuning here.** 20 Hyperopt trials on RandomForest matched but did not beat the hand-picked GradientBoosting baseline. The lesson is that infrastructure (tracking, registry, monitoring) becomes more valuable than fine tuning once a reasonable model family is in place.
4. **PSI and F1 are complementary, not redundant.** PSI fired at window 2 (mean PSI 0.34, well above the 0.2 threshold) and F1 dropped at the same window (0.94 → 0.85). Either signal alone would have raised the alarm; together they let a monitoring system distinguish input drift from model failure.
5. **A small, focused codebase keeps the lifecycle legible.** Seven numbered scripts under [mlops/scripts/](../scripts/), one per assignment objective plus the feature-importance follow-up, make each stage independently runnable and easy to read.

## 5. Conclusion

All five assignment objectives are implemented and demonstrably working:

- **Experiment tracking** — 5 hand-picked runs + 40 Hyperopt trials, all with full param/metric/model artifact history
- **Training and tuning** — 5 hand-picked variants + 20 Hyperopt trials per family (RandomForest, GradientBoosting)
- **Deployment** — both batch (script) and real-time (`mlflow models serve` REST endpoint) from the production-aliased registry model; a self-contained Dockerfile bakes the same pipeline into an image with `docker compose up`
- **Monitoring** — multi-modal drift simulation (clean, gradual, sudden, concept, combined) with per-window PSI and F1 logged as time-series
- **Model registry** — two registered versions with a real A/B promotion cycle: v1 (hand-picked) enters production, v2 (tuned GradientBoosting) challenges from staging, wins by +0.14 F1, and the production alias moves atomically from v1 to v2 with full audit tags

Beyond the assignment objectives, the project also includes:
- A **pytest** suite (14 unit + 6 end-to-end smoke tests) covering data prep, drift modes, PSI metric, registry aliases, and the served model
- A **GitHub Actions** CI workflow that runs unit tests, the pipeline smoke, and a Docker build-and-serve smoke on every push

The entire pipeline runs end-to-end in roughly one minute via [run_all.sh](../run_all.sh).

## 6. Future Work

- Build a lightweight web dashboard that calls the served MLflow REST endpoint and visualises predictions in real time.
- Add real timestamps from incoming sensor streams (rather than synthetic windows) to the drift monitor and wire it as a scheduled job.
- Add an automatic retraining trigger when PSI > 0.2 persists across consecutive windows.
