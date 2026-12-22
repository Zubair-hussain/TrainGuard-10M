---
title: Evaluation results
description: Held-out test F1, accuracy and MAE for TrainGuard-v1 on 60,000 windows of synthetic ML training telemetry, with validation history.
---
# Evaluation results

Scores use 60,000 windows from 10,000 runs never seen in training. The decision threshold is 0.5 for every class.

## Test scores

| Target | F1 | Accuracy | Positive rate |
|---|---:|---:|---:|
| `failure_next_10` | 0.9577 | 0.9970 | 3.58% |
| `oom_next_10` | 0.9337 | 0.9974 | 1.96% |
| `anomaly` | 1.0000 | 1.0000 | 2.47% |
| `reproducible` | 0.8217 | 0.7275 | 71.11% |

Next-step GPU utilization MAE: **0.0799**. Combined test loss: **0.1532**.

Positive rates differ slightly from the [whole dataset](dataset.md) because only the last step of each window is scored.

## Reading the numbers

- **Failure and OOM** are strong, and far above simple rules.
- **Anomaly** is perfect because spikes are added by a clean rule. Do not expect this on real data.
- **Reproducibility** is not better than always answering "yes". See [Baselines](baselines.md).
- **GPU utilization** is at the noise limit. The simulator adds noise with standard deviation 0.1, whose mean absolute size is about 0.0798. No model can do much better.

## Validation history

| Epoch | Loss | Failure F1 | OOM F1 | GPU MAE |
|---:|---:|---:|---:|---:|
| 1 | 0.1568 | 0.928 | 0.912 | 0.0801 |
| 2 | 0.1556 | 0.931 | 0.916 | 0.0803 |
| 3 | 0.1547 | 0.947 | 0.922 | 0.0800 |
| 4 | 0.1548 | 0.951 | 0.923 | 0.0802 |
| 5 | 0.1558 | 0.948 | 0.923 | 0.0798 |
| **6** | **0.1540** | **0.952** | **0.929** | **0.0796** |
| 7 | 0.1553 | 0.942 | 0.920 | 0.0826 |
| 8 | 0.1548 | 0.941 | 0.917 | 0.0799 |
| 9 | 0.1552 | 0.947 | 0.925 | 0.0802 |
| 10 | 0.1543 | 0.947 | 0.928 | 0.0800 |

Epoch 6 had the lowest validation loss, so its weights were published. Results come from one seed, so there are no confidence intervals.

Exact values: [`results/metrics.json`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/results/metrics.json).
