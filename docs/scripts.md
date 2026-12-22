---
title: Script reference
description: What every Python file in the TrainGuard-10M repository does, with command line options, inputs and outputs.
---
# Script reference

| File | Purpose | Options |
|---|---|---|
| `generate.py` | Simulate runs and write Parquet shards | `--out`, `--runs` (a multiple of 10,000) |
| `verify.py` | Check the full dataset in `data/` | None |
| `model.py` | Define the `TrainGuard` network | Imported, not run |
| `train.py` | Train, select, test and export | `--data`, `--out`, `--epochs`, `--repo` |
| `baselines.py` | Score simple rules | `--data`, `--out` |
| `smoke_test.py` | Quick end-to-end check on real shards | None |
| `prepare_notebook.py` | Build the Kaggle notebook | `--username` |
| `kaggle_metadata.py` | Build tags, description, and file and column descriptions for Kaggle | None |
| `publish.py` | Publish data or start Kaggle training | Target, `--username` |
| `collect_model.py` | Download and publish a finished model | `--username` |
| `watch_training.py` | Wait for Kaggle, then collect | `--username` |

## How they connect

```mermaid
flowchart TD
  G[generate.py] --> V[verify.py]
  V --> P[publish.py]
  P --> H[(Hugging Face and Kaggle)]
  N[prepare_notebook.py] --> K[Kaggle training]
  H --> K
  K --> W[watch_training.py]
  W --> C[collect_model.py]
  C --> M[(TrainGuard-v1)]
  V --> B[baselines.py]
```

`train.py --repo NAME` uploads the result to Hugging Face. Leave it out to keep everything local.
