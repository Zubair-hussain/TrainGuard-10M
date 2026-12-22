# TrainGuard-10M: Synthetic ML Training Telemetry Dataset and Failure Prediction Model

[![CI](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/ci.yml/badge.svg)](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/ci.yml)
[![Docs](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/docs.yml/badge.svg)](https://zubair-hussain.github.io/TrainGuard-10M/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Dataset on Hugging Face](https://img.shields.io/badge/dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/zubairH123/TrainGuard-10M)
[![Model on Hugging Face](https://img.shields.io/badge/model-TrainGuard--v1-yellow)](https://huggingface.co/zubairH123/TrainGuard-v1)
[![Dataset on Kaggle](https://img.shields.io/badge/dataset-Kaggle-20BEFF)](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m)

![TrainGuard-10M: Reliable ML ships with telemetry](docs/cover.png)

TrainGuard-10M is an open dataset of **10 million synthetic telemetry rows** from 100,000 simulated machine learning training runs. It comes with a **PyTorch Conv1d + GRU model** that predicts training failures, out-of-memory (OOM) events, gradient anomalies and GPU utilization.

Created and maintained by [Zubair Hussain](https://zubairhussain.xyz).

> [!IMPORTANT]
> All data is simulated. The scores show how well the model learns this simulator, not how it performs on real training jobs.

**[Read the documentation](https://zubair-hussain.github.io/TrainGuard-10M/)**

## Dataset and model links

| Resource | Hugging Face | Kaggle |
|---|---|---|
| **Dataset:** TrainGuard-10M | [zubairH123/TrainGuard-10M](https://huggingface.co/datasets/zubairH123/TrainGuard-10M) | [zubairhussain786/trainguard-10m](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m) |
| **Model:** TrainGuard-v1 | [zubairH123/TrainGuard-v1](https://huggingface.co/zubairH123/TrainGuard-v1) | [Results notebook](https://www.kaggle.com/code/zubairhussain786/trainguard-v1-accuracy-f1-and-parameters) |
| **Discussion** | [Model community](https://huggingface.co/zubairH123/TrainGuard-v1/discussions) | [Can you beat 0.958 F1?](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m/discussion/771346) |

## Table of contents

- [Dataset and model links](#dataset-and-model-links)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Coverage](#coverage)
- [Collection methodology](#collection-methodology)
- [Prediction targets](#prediction-targets)
- [Model](#model)
- [How the pipeline works](#how-the-pipeline-works)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Key research terms](#key-research-terms)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## Results

Scores on 60,000 test windows from 10,000 runs the model never saw:

| Task | Metric | TrainGuard-v1 | Best simple baseline |
|---|---|---:|---:|
| Failure in next 10 steps | F1 | **0.958** | 0.330 |
| OOM in next 10 steps | F1 | **0.934** | 0.300 |
| Gradient anomaly now | F1 | **1.000** | 0.542 |
| Run reproducibility | F1 | 0.822 | **0.831** |
| Next-step GPU utilization | MAE (lower is better) | **0.080** | 0.104 |

The model does not beat always answering "yes" on reproducibility, because that label is mostly random by design. See [Baselines](docs/baselines.md), or the [results notebook on Kaggle](https://www.kaggle.com/code/zubairhussain786/trainguard-v1-accuracy-f1-and-parameters) for every score, chart and layer size. Beat a score? [Share it in the discussion](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m/discussion/771346).

## Quick start

Load the published dataset:

```python
from datasets import load_dataset

rows = load_dataset("zubairH123/TrainGuard-10M", split="train", streaming=True)
print(next(iter(rows)))
```

Or run the pipeline yourself with Python 3.11 or newer:

```bash
git clone https://github.com/Zubair-hussain/TrainGuard-10M.git
cd TrainGuard-10M
pip install -r requirements.txt
python generate.py --out data
python verify.py
python train.py --data data --out model
```

To use the trained weights, follow the [inference guide](docs/inference.md). To train on a hosted GPU, use the [Kaggle guide](docs/kaggle.md).

## Dataset

| Property | Value |
|---|---|
| Rows | 10,000,000 |
| Runs × steps | 100,000 × 100 |
| Split by whole run | 80% train, 10% validation, 10% test |
| Format | 100 Parquet shards, about 438 MB |
| Seed | 42 |

The eight features are `loss`, `gradient_norm`, `gpu_memory_fraction`, `gpu_utilization`, `cpu_utilization`, `step_seconds`, `learning_rate` and `loss_delta`.

The data files are hosted on [Hugging Face](https://huggingface.co/datasets/zubairH123/TrainGuard-10M) and [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m), not in this repository.

## Coverage

| Field | Value |
|---|---|
| Temporal coverage | 21 December 2026, the date the data was generated. It is not a period of real measurements |
| Geospatial coverage | Worldwide. Simulated data describes no real location |

## Collection methodology

All data is computer-generated. No real training runs, hardware or people were measured.

1. [`generate.py`](generate.py) simulates 100,000 training runs of 100 steps each with NumPy, using fixed seed 42.
2. About 35% of runs are assigned a failure event, either an out-of-memory failure or a divergence. Signals such as GPU memory, loss and gradient norm change in the steps before it.
3. Gradient spikes are injected at about 2.5% of steps.
4. Failure and anomaly labels come from these simulated events. `reproducible` is drawn at random, with a lower chance for runs assigned a failure event.
5. Whole runs are split into train, validation and test, so no run appears in two splits.

The [simulator page](docs/simulator.md) has the exact rules.

## Prediction targets

| Target | Type | Question |
|---|---|---|
| `failure_next_10` | Classification | Will this run fail within 10 steps? |
| `oom_next_10` | Classification | Will it run out of memory within 10 steps? |
| `anomaly` | Classification | Is there a gradient spike at this step? |
| `reproducible` | Classification | Is this run marked reproducible? |
| `next_gpu_utilization` | Regression | How busy will the GPU be next step? |

## Model

[TrainGuard-v1](https://huggingface.co/zubairH123/TrainGuard-v1) has 1,484,293 parameters. It reads 16 steps of eight features:

```text
Conv1d(8 → 128) → GELU → 2-layer GRU(384) → Linear(5 outputs)
```

- **Windows:** six non-overlapping 16-step windows per run. No window crosses a run boundary.
- **Normalization:** mean and standard deviation from training rows only.
- **Optimization:** AdamW, learning rate 3e-4, batch size 512, 10 epochs, gradient norm clipped at 1.0, seed 42.
- **Loss:** binary cross-entropy for the four classification targets plus mean squared error for GPU utilization.
- **Selection:** the epoch with the lowest validation loss. The test split was scored once, after selection.

See the [training guide](docs/training.md).

## How the pipeline works

```mermaid
flowchart LR
  A[generate.py] --> B[verify.py]
  B --> C[train.py]
  C --> D[Validation picks checkpoint]
  D --> E[Test scored once]
  E --> F[SafeTensors export]
  B --> G[baselines.py]
```

## Repository structure

```text
generate.py            Simulate runs and write Parquet
verify.py              Check hashes, runs, labels and splits
model.py               Conv1d + GRU network
train.py               Train, evaluate and export
baselines.py           Score simple rules
smoke_test.py          Quick end-to-end check
prepare_notebook.py    Build the Kaggle notebook
publish.py             Publish to Hugging Face and Kaggle
collect_model.py       Download and publish a finished model
watch_training.py      Monitor Kaggle training
kaggle_metadata.py     Build the Kaggle dataset page
kaggle/                Training and results notebooks, dataset page
huggingface/           Dataset and model cards
assets/                Cover image source
results/               Metrics, baselines, config and data hashes
tests/                 Automated tests
docs/                  Documentation site
```

## Documentation

| Topic | Pages |
|---|---|
| Start | [Getting started](docs/getting-started.md) · [FAQ](docs/faq.md) |
| Data | [Dataset card](docs/dataset.md) · [Simulator](docs/simulator.md) · [Features](docs/features.md) · [Targets](docs/targets.md) · [Splits and leakage](docs/splits-and-leakage.md) · [Verification](docs/verification.md) |
| Model | [Architecture](docs/model-architecture.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Baselines](docs/baselines.md) · [Inference](docs/inference.md) |
| Guides | [Kaggle](docs/kaggle.md) · [Publishing](docs/publishing.md) · [Testing](docs/testing.md) · [Scripts](docs/scripts.md) |
| Research | [Reproducibility](docs/reproducibility.md) · [Limitations](docs/limitations.md) · [Glossary](docs/glossary.md) · [References](docs/references.md) |

AI assistants can start from [`llms.txt`](llms.txt).

## Key research terms

| Term | Meaning here |
|---|---|
| Telemetry | Measurements recorded at each training step |
| Prediction horizon | How far ahead a target looks: 10 steps for failure and OOM |
| Window | The 16 consecutive steps given to the model |
| Data leakage | Information the model should not have, which inflates scores |
| Class imbalance | Failures are rare, so accuracy alone is misleading |
| F1 score | Harmonic mean of precision and recall |
| MAE | Average absolute error |
| Counterfactual row | A simulated step after a failure, when a real run would have stopped |

The [glossary](docs/glossary.md) has the full list.

## Limitations

- The simulator is simple: failures build up over 25 steps, and noise is Gaussian.
- Results come from one training seed.
- Baselines are simple rules; stronger models have not been compared.
- Nothing has been validated on real telemetry. Do not use the model to control real jobs.

Read the [full list](docs/limitations.md).

## Contributing

Stronger baselines, more seeds and real-data validation would help most. See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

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

Methods used, by authors not affiliated with this project:

- GRU: [Cho et al. (2014)](https://arxiv.org/abs/1406.1078)
- GELU: [Hendrycks and Gimpel (2016)](https://arxiv.org/abs/1606.08415)
- AdamW: [Loshchilov and Hutter (2017)](https://arxiv.org/abs/1711.05101)
- Gradient norm clipping: [Pascanu et al. (2012)](https://arxiv.org/abs/1211.5063)

The [references page](docs/references.md) has the full list.

## License

Code, generated data and model weights: [Apache-2.0](LICENSE).
