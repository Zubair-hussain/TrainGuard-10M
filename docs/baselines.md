---
title: Baselines
description: Simple baselines for training failure prediction on TrainGuard-10M, and the one task where the neural network does not beat them.
---
# Baselines

A score means little without something to compare it with. [`baselines.py`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/baselines.py) scores simple rules on the same 60,000 test windows as the model.

```bash
python baselines.py --data data
```

## Classification (F1)

| Target | Always "yes" | Best single-feature rule | TrainGuard-v1 |
|---|---:|---:|---:|
| `failure_next_10` | 0.069 | 0.330 (`step_seconds`) | **0.958** |
| `oom_next_10` | 0.039 | 0.300 (`gpu_memory_fraction`) | **0.934** |
| `anomaly` | 0.048 | 0.542 (`gradient_norm`) | **1.000** |
| `reproducible` | **0.831** | 0.831 | 0.822 |

The single-feature rule reads only the last step. Its feature, direction and cutoff are chosen on validation data, then scored once on test.

## Next-step GPU utilization (MAE, lower is better)

| Method | MAE |
|---|---:|
| Repeat the current value | 0.113 |
| Always predict the validation median | 0.104 |
| **TrainGuard-v1** | **0.080** |

## The reproducibility result

About 71% of test windows are "reproducible", so always answering "yes" reaches F1 0.831. The model's 0.822 is slightly lower. Its accuracy is slightly higher: 72.7% against 71.1%.

The label is mostly random by design, so there is little to learn. Do not present the 0.822 as evidence of skill.

## Missing comparisons

These rules are weak because they see one step. Gradient-boosted trees on window statistics and a small MLP would be fairer tests of whether a GRU is needed. [Contributions](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/CONTRIBUTING.md) are welcome.
