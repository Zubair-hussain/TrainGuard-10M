---
title: How the simulator works
description: The exact random process TrainGuard-10M uses to simulate training failures, out-of-memory events, gradient anomalies and GPU telemetry.
---
# How the simulator works

[`generate.py`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/generate.py) draws hidden causes for each run, then derives the visible telemetry from them.

## Hidden causes

| Variable | Rule |
|---|---|
| `risky` | True for a run with probability 0.35 |
| `event` | For risky runs, a whole step drawn uniformly from 30 to 110. Other runs get 200, meaning no event |
| `oom` | True with probability 0.55. Decides whether an event is out-of-memory or a divergence |
| `progress` | Rises from 0 to 1 over the 25 steps before the event, then stays at 1 |

## Visible signals

With step \(t\), progress \(p\), and Gaussian noise \(\epsilon_\sigma\) of standard deviation \(\sigma\):

| Signal | Formula |
|---|---|
| Loss | \(2e^{-t/40} + 3p\,[\text{not oom}] + \epsilon_{0.08}\), at least 0.01 |
| Gradient norm | \(1 + 6p\,[\text{not oom}] + \epsilon_{0.2}\), at least 0.01, plus anomaly spikes |
| GPU memory | \(U(0.25, 0.6) + 0.15t/100 + 0.5p\,[\text{oom}] + \epsilon_{0.03}\), clipped to 0–1 |
| GPU utilization | \(0.7 - 0.25p + \epsilon_{0.1}\), clipped to 0–1 |
| CPU utilization | \(0.45 + \epsilon_{0.12}\), clipped to 0–1 |
| Step seconds | \(0.1 + 0.12\,\text{mem} + 0.15p + \epsilon_{0.02}\), at least 0.01 |
| Learning rate | \(U(0.0001, 0.01)\), constant within a run |

An anomaly is added independently to 2.5% of steps. It raises the gradient norm by a value between 3 and 8.

## What this means

- **OOM runs** show rising memory. **Divergence runs** show rising loss and gradient norm.
- Both show falling GPU utilization and slower steps.
- CPU utilization is pure noise, and learning rate is unrelated to every target. They act as distractors.
- Runs continue after their event. Those later rows are counterfactual: a real failed run would have stopped.
