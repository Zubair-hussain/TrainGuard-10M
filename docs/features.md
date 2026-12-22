---
title: Telemetry features
description: The eight training telemetry features in TrainGuard-10M, including gradient norm, GPU memory and step time, and what each one signals.
---
# Telemetry features

The model reads eight channels, in this order.

| # | Feature | Meaning | Signal in this simulator |
|---:|---|---|---|
| 1 | `loss` | Training loss | Rises before divergence |
| 2 | `gradient_norm` | Size of the gradient vector | Rises before divergence; jumps on anomalies |
| 3 | `gpu_memory_fraction` | Share of GPU memory in use, 0–1 | Rises before OOM |
| 4 | `gpu_utilization` | Share of time the GPU is busy, 0–1 | Falls before any event |
| 5 | `cpu_utilization` | Share of CPU in use, 0–1 | None (noise) |
| 6 | `step_seconds` | Time per training step | Rises before any event |
| 7 | `learning_rate` | Optimizer step size | None (constant per run) |
| 8 | `loss_delta` | Loss now minus loss one step ago; 0 at step 0 | Change in loss |

## Order and normalization

Order matters because the network has no column names. Each feature is standardized with the training split's mean and standard deviation:

```text
normalized = (value - mean) / std
```

The fitted values are in [`results/model-config.json`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/results/model-config.json).

## Columns to leave out

Never feed `run_id`, `step`, `source` or any target to a model. `step` reveals position in the run, and targets reveal the answer.
