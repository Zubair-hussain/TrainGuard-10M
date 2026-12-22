---
license: apache-2.0
language:
- en
pretty_name: "TrainGuard-10M: Synthetic ML Training Telemetry"
size_categories:
- 10M<n<100M
task_categories:
- tabular-classification
- time-series-forecasting
tags:
- synthetic
- training-telemetry
- failure-prediction
- anomaly-detection
- out-of-memory
- gpu-utilization
- mlops
- time-series
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train/*.parquet
  - split: validation
    path: data/validation/*.parquet
  - split: test
    path: data/test/*.parquet
---
# TrainGuard-10M: Synthetic ML Training Telemetry

![TrainGuard-10M cover](https://zubair-hussain.github.io/TrainGuard-10M/cover.png)

**10 million rows of synthetic machine learning training telemetry** for failure prediction, out-of-memory (OOM) prediction, anomaly detection and GPU utilization forecasting. Created and maintained by [Zubair Hussain](https://zubairhussain.xyz).

**[Read the full documentation](https://zubair-hussain.github.io/TrainGuard-10M/)** · [GitHub](https://github.com/Zubair-hussain/TrainGuard-10M) · [Trained model](https://huggingface.co/zubairH123/TrainGuard-v1) · [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m)

> All data is simulated. It is not real hardware telemetry or evidence of production reliability.

## Load it

```python
from datasets import load_dataset

rows = load_dataset("zubairH123/TrainGuard-10M", split="train", streaming=True)
print(next(iter(rows)))
```

## Contents

10,000,000 rows from 100,000 simulated runs of 100 steps. Whole runs are split 80/10/10 into train, validation and test. `manifest.json` lists counts, the seed and SHA-256 hashes.

**Features:** `loss`, `gradient_norm`, `gpu_memory_fraction`, `gpu_utilization`, `cpu_utilization`, `step_seconds`, `learning_rate`, `loss_delta`.

| Target | Task | Positive rows |
|---|---|---:|
| `failure_next_10` | Failure in the next 10 steps | 3.25% |
| `oom_next_10` | Out-of-memory failure in the next 10 steps | 1.78% |
| `anomaly` | Gradient spike injected at this step | 2.50% |
| `reproducible` | Simulated run-level label | 71.01% |
| `next_gpu_utilization` | GPU utilization at the next step | n/a |

## Coverage

| Field | Value |
|---|---|
| Temporal coverage | 21 December 2026, the date the data was generated. It is not a period of real measurements |
| Geospatial coverage | Worldwide. Simulated data describes no real location |

## Collection methodology

All data is computer-generated. No real training runs, hardware or people were measured.

1. `generate.py` simulates 100,000 training runs of 100 steps each with NumPy, using fixed seed 42.
2. About 35% of runs are assigned a failure event, either an out-of-memory failure or a divergence. Signals such as GPU memory, loss and gradient norm change in the steps before it.
3. Gradient spikes are injected at about 2.5% of steps.
4. Failure and anomaly labels come from these simulated events. `reproducible` is drawn at random, with a lower chance for runs assigned a failure event.
5. Whole runs are split into train, validation and test, so no run appears in two splits.

**Sources:** [generator code](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/generate.py) and [simulator rules](https://zubair-hussain.github.io/TrainGuard-10M/simulator/).

## Use it correctly

- Rows are ordered by `run_id`, then `step`. Never split rows from one run across partitions.
- Use only current and past feature columns as inputs, never targets, `source`, `step` or `run_id`.
- Ignore `next_gpu_utilization` where `next_gpu_valid` is false (step 99).
- Report F1 as well as accuracy, because failures are rare.

## Limitations

- Events after the recorded run can still be future labels within the 10-step horizon.
- Rows after an event are counterfactual simulated trajectories. A real run would have stopped.
- `reproducible` is a noisy simulated attribute, not a measured repeat experiment.
- Some targets share simulator causes with the features, so high scores may reflect learned simulator rules.
- No claim of generalization to real training runs is made.

See the [dataset card](https://zubair-hussain.github.io/TrainGuard-10M/dataset/), [simulator rules](https://zubair-hussain.github.io/TrainGuard-10M/simulator/) and [baselines](https://zubair-hussain.github.io/TrainGuard-10M/baselines/).

## Citation

```bibtex
@misc{hussain2026trainguard10m,
  author = {Hussain, Zubair},
  title  = {TrainGuard-10M: Synthetic Machine Learning Training Telemetry},
  year   = {2026},
  url    = {https://github.com/Zubair-hussain/TrainGuard-10M}
}
```

The [Kaggle copy](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m) has the DOI [10.34740/KAGGLE/DSV/24760624](https://doi.org/10.34740/KAGGLE/DSV/24760624).

**Related work:** the [TrainGuard-v1](https://huggingface.co/zubairH123/TrainGuard-v1) model trained on this data uses the GRU from [Cho et al. (2014)](https://arxiv.org/abs/1406.1078). See all [references](https://zubair-hussain.github.io/TrainGuard-10M/references/).

## License

Apache-2.0. Generation code is included in `generate.py`.
