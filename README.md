# TrainGuard-10M: Synthetic ML Training Telemetry Dataset and Failure Prediction Model

[![CI](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/ci.yml/badge.svg)](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/ci.yml)
[![Docs](https://github.com/Zubair-hussain/TrainGuard-10M/actions/workflows/docs.yml/badge.svg)](https://zubair-hussain.github.io/TrainGuard-10M/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Dataset on Hugging Face](https://img.shields.io/badge/dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/zubairH123/TrainGuard-10M)
[![Model on Hugging Face](https://img.shields.io/badge/model-TrainGuard--v1-yellow)](https://huggingface.co/zubairH123/TrainGuard-v1)
[![Dataset on Kaggle](https://img.shields.io/badge/dataset-Kaggle-20BEFF)](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m)

![TrainGuard-10M: Reliable ML ships with telemetry](docs/cover.png)

TrainGuard-10M is an open dataset of **10 million synthetic telemetry rows** from 100,000 simulated machine learning training runs. It comes with a **PyTorch Conv1d + GRU model** that predicts training failures, out-of-memory (OOM) events, gradient anomalies and GPU utilization.

> [!IMPORTANT]
> All data is simulated. The scores show how well the model learns this simulator, not how it performs on real training jobs.

**[Read the documentation](https://zubair-hussain.github.io/TrainGuard-10M/)**

## Table of contents

- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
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

## Prediction targets

| Target | Type | Question |
|---|---|---|
| `failure_next_10` | Classification | Will this run fail within 10 steps? |
| `oom_next_10` | Classification | Will it run out of memory within 10 steps? |
| `anomaly` | Classification | Is there a gradient spike at this step? |
| `reproducible` | Classification | Is this run marked reproducible? |
| `next_gpu_utilization` | Regression | How busy will the GPU be next step? |

## Model

TrainGuard-v1 has 1,484,293 parameters. It reads 16 steps of eight features:

```text
Conv1d(8 → 128) → GELU → 2-layer GRU(384) → Linear(5 outputs)
```

It was trained for 10 epochs with AdamW. Validation loss selected the checkpoint, and the test set was scored once.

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

## License

Code, generated data and model weights: [Apache-2.0](LICENSE).
