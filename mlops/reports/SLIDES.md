# Presentation Outline (skeleton, fill in before June lectures)

8 minutes total. Aim for about 1 slide per minute plus 1 or 2 demo slides.

---

## Slide 1: Title
- LineProtect: Conveyor Anomaly Detection with MLflow
- AIN-3009 MLOps Term Project
- Can Kısacık, May/June 2026

## Slide 2: Problem and Domain
- Industrial conveyor line with 4 motors
- Real time current and torque sensors
- Goal: detect anomalies before they cause downtime
- Why this domain: real CAN bus data exercises every MLflow lifecycle stage

## Slide 3: Dataset and Why Synthetic Injection
- 11,944 rows, 1 minute samples, 4 motors
- 8 raw sensor features plus 6 torque deviation features
- **First try**: IQR only labels. F1 = 1.0. Label leak, problem too easy.
- **Fix**: inject 3 anomaly classes that look like real faults:
  - Torque spikes (about 2%): bearing seize or debris
  - Drift windows (about 3%): wear or calibration drift
  - Correlation breaks (about 2%): driver or sensor fault
- Final anomaly rate: **15.68%**. The problem is now a real ML problem.

## Slide 4: Architecture Diagram
- Draw with Excalidraw or draw.io
- Raw CSV to 7 pipeline scripts to MLflow tracking (SQLite plus local artifacts) to Registry to Serve
- Show data flow and the 5 objectives mapped to the scripts

## Slide 5: Experiments and Tuning (Objectives 1 and 2)
- 5 model variants logged: RF x 2, GB x 2, LogReg baseline
- Best hand picked: gradient_boosting_deep. **F1 = 0.9596**
- LogReg baseline F1 = 0.16. Confirms the problem needs non linear models.
- Hyperopt TPE, 20 trials per family for RF and GB. Nested MLflow runs.
- Tuned GradientBoosting wins: **F1 = 0.9610**
- **Screenshot: MLflow UI experiments page with the 5 runs sorted by F1**

## Slide 6: Registry and Deployment (Objectives 3 and 5)
- v1: best hand picked model registered, aliased staging then production
- v2: best tuned model registered, aliased staging, A/B vs v1
- v2 beats v1 by +0.14 F1, production alias moves to v2 in one call
- Deployment modes:
  - Batch: `mlflow.pyfunc.load_model("models:/lineprotect-anomaly-detector@production")`
  - REST: `mlflow models serve` then `POST /invocations`
  - Docker: `docker compose up` brings up serve and UI together
- **Screenshot: MLflow Registry showing v1 (demoted) and v2 (production)**

## Slide 7: Monitoring and Drift (Objective 4)
- 5 windows, each with a different drift mode: clean, gradual, sudden, concept, combined
- PSI and F1 react differently per mode:
  - Sudden: PSI = 4.0, F1 = 0.76. Both fire hard.
  - Concept: PSI only 0.46 but F1 = 0.28. Input only monitor would miss this.
- Together PSI and F1 catch both input shift and broken input to output relation
- **Screenshot: MLflow metric plot with PSI and F1 across the 5 windows**

## Slide 8: Conclusions and Future Work
- All 5 lifecycle stages done, runnable with one command (`bash mlops/run_all.sh`)
- Two monitoring signals working together: PSI (cause) and F1 (effect)
- Picking the right model family matters more than tuning
- pytest CI plus Docker on every push
- Future: small dashboard on the REST endpoint, automatic retraining when PSI stays above 0.2

---

## Demo backup (in case live demo fails)
- Have a screen recording of:
  1. `bash mlops/run_all.sh` running end to end (about 1 min)
  2. MLflow UI tour (experiments, registry, metrics)
  3. `curl` against the `mlflow models serve` REST endpoint

## Speaker notes (opening hook, write this last)
- "Most ML projects do not break at training time. They break at handover, when the model leaves the notebook. LineProtect shows how MLflow closes that gap."
- Optional: "Our first model got F1 = 1.0 and that was a problem, not a success. Here is why."
