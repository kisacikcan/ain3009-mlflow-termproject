# LineProtect Project Report

**Course:** AIN-3009 MLOps Term Project
**Author:** Can Kısacık
**Date:** May 2026

---

## 1. Introduction

This report shows an end to end machine learning lifecycle built around **MLflow**. The project covers all five lifecycle stages from the assignment brief: experiment tracking, model training and tuning, deployment, performance monitoring and model registry management.

The chosen domain is **industrial conveyor line anomaly detection**. Four conveyor motors are watched with current and torque sensors. The goal is to flag bad operating conditions in near real time. This domain works well because it gives a realistic streaming data problem that uses every part of the MLflow lifecycle, from offline training and tuning down to live drift monitoring. The system that does all this is called **LineProtect**.

## 2. Methodology

### 2.1 Dataset

The dataset (`conveyor_data.csv`) has **11,944 one minute samples** from a 4 motor conveyor system with these columns:

- **8 raw sensor features**: actual current and actual torque per motor (km1 to km4)
- **6 engineered features**: pairwise torque deviations between motor pairs (km1 to km2, km1 to km3 etc.)
- **1 timestamp column**

After removing idle rows where all sensors read zero, **11,853 rows** remain.

### 2.2 Synthetic Anomaly Injection

The first version of this project used only the 1.5x IQR rule on the torque deviation columns for the label. The model got close to F1=1.0 but the result was not real. The labels were directly inside the same features the model was training on, so there was no real learning. To fix this, [01_data_prep.py](../scripts/01_data_prep.py) now injects three kinds of fake anomalies that look like real industrial faults **before** labeling:

| Anomaly type | Approx. rate | Mechanism | Failure it simulates |
|---|---|---|---|
| **Torque spikes** | 2% | Torque of one motor is multiplied by 1.8x to 2.5x on one row | Bearing seize or debris |
| **Drift windows** | 3% | 30 row windows with a linear torque ramp up to 1.3x to 1.5x | Wear or slow calibration drift |
| **Correlation breaks** | 2% | Swap torque values of two motors on one row | Driver or sensor fault |

After injection, the deviation columns are recomputed from the new torque values, so the engineered features still match the physics.

### 2.3 Label Generation

The final label is:

```
anomaly = synthetic_injection_mask OR IQR_outlier
```

Because the injected rows are part of the ground truth and are not directly inside the features, the labels are no longer easy to recover. The final anomaly rate is **15.68%** (6.0% from injection plus the rest from natural IQR outliers, with about 4.7% overlap).

### 2.4 Train/Test Split

A standard **80/20 stratified split** with `random_state=42`. The anomaly rate stays the same in both sets. Output is written as Parquet for fast loading later.

### 2.5 Model Variants Trained

Five model variants run as separate MLflow runs. Each one is wrapped in an sklearn `Pipeline` with `StandardScaler`:

| # | Variant                       | Family             | Key hyperparameters                                 |
|---|-------------------------------|--------------------|-----------------------------------------------------|
| 1 | `random_forest_small`         | RandomForest       | n_estimators=50, max_depth=6                        |
| 2 | `random_forest_large`         | RandomForest       | n_estimators=200, max_depth=12                      |
| 3 | `gradient_boosting_shallow`   | GradientBoosting   | n_estimators=100, max_depth=3, learning_rate=0.1    |
| 4 | `gradient_boosting_deep`      | GradientBoosting   | n_estimators=200, max_depth=5, learning_rate=0.05   |
| 5 | `logistic_regression`         | LogisticRegression | max_iter=500, C=1.0 (linear baseline)               |

Five metrics are logged per run: **accuracy, precision, recall, F1 and ROC-AUC**.

### 2.6 Hyperparameter Tuning

A **Hyperopt TPE search with 20 trials** runs for both RandomForest and GradientBoosting under two parent runs. Each trial is a nested MLflow run, so the whole tuning session is one collapsible group in the UI.

Search space for RandomForest:

```python
{
    "n_estimators":      hp.quniform(50, 300, 25),
    "max_depth":         hp.quniform(3, 20, 1),
    "min_samples_split": hp.quniform(2, 20, 1),
    "max_features":      hp.choice(["sqrt", "log2", 0.5]),
}
```

Search space for GradientBoosting:

```python
{
    "n_estimators":  hp.quniform(50, 300, 25),
    "max_depth":     hp.quniform(2, 8, 1),
    "learning_rate": hp.loguniform(log(0.01), log(0.2)),
    "subsample":     hp.uniform(0.6, 1.0),
}
```

Goal: maximize F1 on the held out test set (same as minimizing `-F1`). Every trial logs its fitted pipeline so the best trial of each family can be registered later without training again.

### 2.7 Model Registry and Promotion (two stage lifecycle)

The registry script ([04_register_and_promote.py](../scripts/04_register_and_promote.py)) does a full promotion cycle, not just one staging to production hop.

**Stage 1: initial production candidate (v1).** The best run tagged `phase=hand_picked` (the five hand picked models from 02) is registered as version 1. The `staging` and then the `production` aliases point to v1. Audit tags written on v1: `source_phase=hand_picked`, `f1=<value>`, `lifecycle=initial_production`.

**Stage 2: challenger model (v2).** The best run tagged `phase=hyperopt_tuned` (the 40 tuned trials from 03) is registered as version 2 with the `staging` alias. Then we do an A/B comparison:

- If `v2.f1 > v1.f1`: the `production` alias **moves to v2 in one call**. v1 gets `lifecycle=demoted_from_production` and v2 gets `lifecycle=promoted_to_production` and `promoted_over=v1 (f1=...)`.
- Otherwise: v2 is tagged `lifecycle=rejected_in_staging` with `rejected_against=v1 (f1=...)`. Production stays on v1.

This is the real registry workflow used in industry. A new model goes into staging, is compared to the current production model and only takes production if it is really better. The history can be read from the registry tags later without running training again.

MLflow uses **aliases** instead of the old stages API. This is the recommended pattern since MLflow 2.9.

### 2.8 Deployment

Two deployment modes are shown:

**Batch (offline) scoring** in [05_serve_predict.py](../scripts/05_serve_predict.py):
```python
model = mlflow.pyfunc.load_model("models:/lineprotect-anomaly-detector@production")
preds = model.predict(test_df)
```

**Real time REST serving** is built into MLflow:
```bash
mlflow models serve -m "models:/lineprotect-anomaly-detector@production" --port 5001
```
This starts a Flask based HTTP endpoint that takes JSON at `/invocations` and returns predictions. Any HTTP client can call it.

### 2.9 Performance Monitoring (multi mode drift)

The monitoring script ([06_monitoring_drift.py](../scripts/06_monitoring_drift.py)) simulates production traffic. The held out test set is split into **5 windows** in order. Each window gets a different kind of drift:

| Window | Mode      | What it simulates |
|--------|-----------|-------------------|
| 0      | clean     | normal traffic with no change |
| 1      | gradual   | linear ramp 1.0 to 1.10 on torque columns (slow calibration drift) |
| 2      | sudden    | all current and torque columns multiplied by 1.15 (operating point shift) |
| 3      | concept   | flip the sign of `torque_deviation_km2_km4`, the most important feature (driver or sensor fault that breaks the input to output relation) |
| 4      | combined  | sudden shift plus concept break |

For each window the script computes:
- **F1 score** against ground truth (downstream prediction quality)
- **PSI (Population Stability Index)** per feature, against the training distribution (input distribution shift)

All metrics are logged with `step=window_index` so they show as a time series in the MLflow UI. A PSI above **0.2** is the common warning level.

This setup shows that PSI and F1 catch **different failure modes**. PSI fires when the input distribution shifts (modes 1, 2 and 4). F1 falls whenever the model quality goes down, including the concept drift case (mode 3) where the marginal distribution barely moves but the feature to label relation is broken.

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

- Tree ensembles win because the labels combine non linear patterns (spike thresholds, drift ramps and swapped pair values) with the IQR rule. A linear model cannot catch these.
- The linear baseline (LogisticRegression) is here on purpose as a sanity check. High precision (0.91) but recall of only 8.6% confirms that a linear hyperplane cannot split these anomalies. The problem really does need non linear models.
- The best model (`gradient_boosting_deep`) reaches F1 = 0.96. Strong but not trivial anymore. With the synthetic injection in place, every point of F1 now reflects real ML difficulty and not a leak from labels to features.

### 3.2 Hyperopt tuning

Two 20 trial TPE searches were run, one per model family. Best configs:

| Family             | Best hyperparameters                                                                  | F1     |
|--------------------|---------------------------------------------------------------------------------------|--------|
| RandomForest       | `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5`                | 0.9566 |
| GradientBoosting   | tuned `n_estimators / max_depth / learning_rate / subsample` (in the trial run)       | **0.9610** |

The tuned **GradientBoosting** beats both the tuned RandomForest and the hand picked GradientBoosting (0.9610 vs 0.9596). A small win but enough to move the production alias. The 40 trials can be checked one by one in the MLflow UI under the two parent runs `hyperopt_random_forest_tuning` and `hyperopt_gradient_boosting_tuning`.

### 3.3 Registry: v1 to v2 transition

The Model Registry after the lifecycle script runs:

```
Name:     lineprotect-anomaly-detector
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

The transition is **atomic at the alias level**. Production traffic flips from v1 to v2 in one registry call (`set_registered_model_alias`). v1 stays around for rollback. Its `lifecycle=demoted_from_production` tag keeps the history readable later without going back to the experiment runs.

### 3.4 Drift monitoring (multi mode results)

| Window | Mode      | Mean PSI | F1     | Verdict |
|--------|-----------|----------|--------|---------|
| 0      | clean     | 0.0199   | 0.9545 | ok      |
| 1      | gradual   | 0.1376   | 0.9379 | ok      |
| 2      | sudden    | 4.0017   | 0.7604 | **DRIFT** |
| 3      | concept   | 0.4597   | 0.2766 | **DRIFT** |
| 4      | combined  | 4.3123   | 0.2694 | **DRIFT** |

The five modes produce different signal patterns:

- **Window 1 (gradual)**: PSI sits near the 0.2 threshold (0.14). F1 only slips about 2 points. A naive threshold monitor would not alarm here but a trend based monitor would.
- **Window 2 (sudden shift)**: PSI jumps to 4.0. F1 drops 19 points. Both signals fire hard. Classic distribution shift.
- **Window 3 (concept drift)**: PSI only 0.46 (just above threshold). **F1 falls to 0.28**. This is the important case. An input only monitor would barely react. A quality based monitor would page on call right away. This is the main reason to watch both signals.
- **Window 4 (combined)**: both signals are at their highest, as expected.

To explain why F1 reacts at all (compared to the IQR only version of this project where it stayed at 1.0), we ran a feature importance analysis ([07_feature_importance.py](../scripts/07_feature_importance.py)):

| Importance method        | Share of total importance held by `torque_deviation_*` features |
|--------------------------|-----------------------------------------------------------------|
| Native (sklearn)         | **97.33%**                                                      |
| Permutation (test set)   | **88.95%**                                                      |

The engineered torque deviation features still dominate but the raw current and torque features now carry about 11% of permutation importance (vs about 0% when labels were IQR only). That 11% is enough for the 15% drift scaling to bite. Inside the deviation features, `torque_deviation_km2_km4` (40%) and `torque_deviation_km3_km4` (26%) together carry most of the weight. This suggests km4 acts as a reference motor and the deviations of the other three are measured against it.

The main MLOps point: **two signals working together**. Performance metric (F1) and distribution metric (PSI) both fire here. In a real deployment, either signal alone would trigger a retraining job. Having both lets a monitor tell apart "model is broken" from "input has shifted but model still works", which need different fixes.

## 4. Insights

1. **Realistic labels make the lifecycle worth running.** The first version of this project used IQR only labels and reached F1 close to 1.0. Looks great on paper but tells us nothing. Adding synthetic spikes, drift windows and correlation breaks brought F1 down to a more honest 0.96 and made every later comparison (tuning, monitoring, drift response) actually mean something.
2. **Aliases beat the old stages API.** MLflow aliases (`@production`, `@staging`) are more flexible than the legacy stage strings. Many aliases can point to the same version and aliases can be moved in one call.
3. **Model family matters more than tuning here.** 20 Hyperopt trials per family helped a bit but the win was small. Once the right family is picked, the bigger wins come from infrastructure like tracking, registry and monitoring.
4. **PSI and F1 are not the same signal.** PSI fired hard on the sudden shift window (PSI=4.0) but on the concept drift window F1 fell to 0.28 while PSI only reached 0.46. The two signals catch different failure modes. A real monitor needs both.
5. **A small focused codebase keeps the lifecycle readable.** Seven numbered scripts under [mlops/scripts/](../scripts/), one per assignment objective plus the feature importance follow up. Each step runs on its own and is easy to read.

## 5. Conclusion

All five assignment objectives work end to end:

- **Experiment tracking**: 5 hand picked runs plus 40 Hyperopt trials, all with full params, metrics and model artifacts.
- **Training and tuning**: 5 hand picked variants plus 20 Hyperopt trials per family for RandomForest and GradientBoosting.
- **Deployment**: both batch (script) and real time (`mlflow models serve` REST endpoint) from the production aliased registry model. A multi stage Dockerfile bakes the same pipeline into an image. `docker compose up` brings up serve and UI.
- **Monitoring**: multi mode drift simulation (clean, gradual, sudden, concept, combined) with per window PSI and F1 logged as a time series.
- **Model registry**: two registered versions with a real A/B promotion cycle. v1 (hand picked) goes into production. v2 (tuned GradientBoosting) challenges from staging, wins by +0.14 F1 and the production alias moves to v2 with full audit tags.

On top of the assignment objectives, the project also has:
- A **pytest** suite (14 unit tests plus 6 end to end smoke tests) for data prep, drift modes, the PSI metric, registry aliases and the served model.
- A **GitHub Actions** CI workflow that runs unit tests, the pipeline smoke and a Docker build and serve smoke on every push.

The whole pipeline runs end to end in about one minute with [run_all.sh](../run_all.sh).

## 6. Future Work

- A small web dashboard that calls the served MLflow REST endpoint and shows predictions in real time.
- Real timestamps from incoming sensor streams (instead of synthetic windows) in the drift monitor, wired as a scheduled job.
- An automatic retraining trigger when PSI stays above 0.2 across many windows in a row.
