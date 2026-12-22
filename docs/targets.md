---
title: Prediction targets
description: Definitions of the TrainGuard-10M targets for training failure prediction, OOM prediction, gradient anomaly detection and GPU utilization forecasting.
---
# Prediction targets

Each target is defined at a step \(t\). The model predicts it from the 16 steps ending at \(t\).

| Target | Type | Definition |
|---|---|---|
| `failure_next_10` | Binary | The event falls in steps \(t+1\) to \(t+10\) |
| `oom_next_10` | Binary | Same, and the event is out-of-memory |
| `anomaly` | Binary | A gradient spike was injected at step \(t\) |
| `reproducible` | Binary | Simulated run-level attribute |
| `next_gpu_utilization` | Regression | GPU utilization at step \(t+1\) |

## Details that matter

**OOM is a subset of failure.** Every row with `oom_next_10 = 1` also has `failure_next_10 = 1`. `verify.py` checks this.

**Failure means upcoming, not past.** After the event the label returns to 0, even though the telemetry still looks unhealthy. A model must separate "about to fail" from "already failed".

**Events can fall after the recording.** An event at step 105 gives positive labels at steps 95–99, although the run ends at step 99.

**Anomaly is detection, not forecasting.** The spike is visible in the same step it labels.

**Reproducibility is mostly chance.** It is true with probability 0.85 for normal runs and 0.45 for risky ones. No repeat experiment is simulated. Telemetry only hints at whether a run was risky, so perfect prediction is impossible.
