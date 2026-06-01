# Presentation Outline (skeleton — fill in before June lectures)

8 minutes total. Aim for ~1 slide per minute + 1-2 demo slides.

---

## Slide 1 — Title
- Conveyor Anomaly Detection with MLflow
- AIN-3009 MLOps Term Project
- Can Kısacık — May/June 2026

## Slide 2 — Problem & Domain
- Industrial conveyor line, 4 motors
- Real-time current + torque telemetry
- Goal: detect anomalies before they cause downtime
- Why this domain? Real CAN-bus telemetry exercises every MLflow lifecycle stage

## Slide 3 — Dataset & Why Synthetic Injection
- 11,944 rows, 1-min sampling, 4 motors
- 8 raw sensor features + 6 torque-deviation features
- **First attempt:** IQR-only labels → F1 = 1.0 (label leakage, trivial problem)
- **Fix:** inject 3 anomaly classes that mimic real failures:
  - Torque spikes (~2%) → bearing seize / debris
  - Drift windows (~3%) → wear / calibration drift
  - Correlation breaks (~2%) → driver / sensor fault
- Final anomaly rate: **15.68%**, problem is now genuinely non-trivial

## Slide 4 — Architecture Diagram
- (draw with Excalidraw or draw.io)
- Raw CSV → 7 pipeline scripts → MLflow tracking (SQLite + local artifacts) → Registry → Serve
- Show data flow + the 5 objectives mapped to scripts

## Slide 5 — Experiments & Tuning (Objectives 1 + 2)
- 5 model variants logged: RF×2, GB×2, LogReg baseline
- Best: gradient_boosting_deep, **F1 = 0.9596**
- LogReg baseline F1 = 0.16 → confirms problem requires non-linear models
- Hyperopt TPE, 20 trials, nested MLflow runs → best RF F1 = 0.9566
- Insight: **model-family choice dominates over hyperparameter tuning**
- **Screenshot: MLflow UI experiments page with the 5 runs sorted by F1**

## Slide 6 — Registry & Deployment (Objectives 3 + 5)
- Best run registered as `conveyor-anomaly-detector` v1
- Aliases: `staging` → `production` (transition via modern alias API)
- Deployment modes:
  - Batch: `mlflow.pyfunc.load_model("models:/...@production")`
  - REST: `mlflow models serve` → `POST /invocations`
- **Screenshot: MLflow Registry showing v1 with both aliases**

## Slide 7 — Monitoring & Drift (Objective 4)
- 5 sequential windows simulating streaming traffic
- Synthetic +15% drift injected from window 2
- Both signals fire together:
  - PSI: 0.02 → 7.0 (well above the 0.2 threshold)
  - F1:  0.94 → 0.67 (a 30-point collapse)
- Feature importance analysis explains why: raw current/torque now carry ~11% of model importance, so the drift bites
- **Screenshot: MLflow metric plot showing mean_psi + F1 over the 5 windows side-by-side**

## Slide 8 — Conclusions & Future Work
- All 5 lifecycle stages implemented, runnable in 1 command (`bash mlops/run_all.sh`)
- Two complementary monitoring signals (PSI = cause, F1 = effect) — both fire on real drift
- Tuning matters less than picking the right model family
- Future: lightweight dashboard on the REST endpoint, automated retraining triggered by PSI

---

## Demo backup (in case live demo fails)
- Have screen recording of:
  1. `bash mlops/run_all.sh` running end-to-end (~1 min)
  2. MLflow UI walk-through (experiments → registry → metrics)
  3. `curl` against `mlflow models serve` REST endpoint

## Speaker notes — opening hook (write this last)
- "Most ML projects break not at training time but at handover — when the model leaves the notebook. This project shows how MLflow closes that gap."
- Optional: "Our first model got F1 = 1.0 and that was a problem, not a success — here's why."
