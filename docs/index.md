---
title: Synthetic ML training telemetry dataset
description: TrainGuard-10M is an open dataset of 10 million synthetic ML training telemetry rows, with a PyTorch Conv1d + GRU model for failure, OOM and anomaly prediction.
---
# TrainGuard-10M: synthetic training telemetry for ML failure prediction

TrainGuard-10M is an open benchmark for predicting problems in machine learning training runs. It has three parts:

- **A dataset** of 10,000,000 synthetic telemetry rows from 100,000 simulated runs.
- **A model**, TrainGuard-v1, a 1,484,293-parameter Conv1d + GRU network in PyTorch.
- **The full pipeline** to generate, verify, train, evaluate and publish both.

!!! warning "All data is simulated"
    No row was measured on real hardware. Scores describe how well a model learns this simulator, not how it would perform on a real cluster. See [Limitations](limitations.md).

## Get it

| Resource | Link |
|---|---|
| Dataset | [Hugging Face](https://huggingface.co/datasets/zubairH123/TrainGuard-10M) · [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m) |
| Trained model | [TrainGuard-v1 on Hugging Face](https://huggingface.co/zubairH123/TrainGuard-v1) |
| Training notebook | [Kaggle](https://www.kaggle.com/code/zubairhussain786/trainguard-10m-training-and-hugging-face-export) |
| Results notebook | [Scores, charts and parameters on Kaggle](https://www.kaggle.com/code/zubairhussain786/trainguard-v1-accuracy-f1-and-parameters) |
| Discussion | [Share your score](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m/discussion/771346) |
| Source code | [GitHub](https://github.com/Zubair-hussain/TrainGuard-10M) |

## Test results at a glance

| Task | Model | Best simple baseline |
|---|---:|---:|
| Failure in next 10 steps (F1) | **0.958** | 0.330 |
| Out-of-memory in next 10 steps (F1) | **0.934** | 0.300 |
| Gradient anomaly now (F1) | **1.000** | 0.542 |
| Run reproducibility (F1) | 0.822 | **0.831** |
| Next-step GPU utilization (MAE, lower is better) | **0.080** | 0.104 |

The model does not beat the baseline on reproducibility. [Baselines](baselines.md) explains why.

## Where to go next

- New here? [Getting started](getting-started.md)
- Using the data? [Dataset](dataset.md), [Features](features.md) and [Targets](targets.md)
- Using the model? [Inference](inference.md)
- Unsure about a term? [Glossary](glossary.md)
