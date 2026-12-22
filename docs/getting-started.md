---
title: Getting started
description: Load the TrainGuard-10M dataset from Hugging Face, or generate, verify and train on it locally with Python and PyTorch.
---
# Getting started

## Load the published dataset

```python
from datasets import load_dataset

rows = load_dataset("zubairH123/TrainGuard-10M", split="train", streaming=True)
print(next(iter(rows)))
```

Streaming avoids downloading all 438 MB first.

## Run the pipeline locally

You need Python 3.11 or newer and about 500 MB of free disk space.

```bash
git clone https://github.com/Zubair-hussain/TrainGuard-10M.git
cd TrainGuard-10M
pip install -r requirements.txt
python generate.py --out data
python verify.py
python smoke_test.py
python train.py --data data --out model --epochs 10
```

| Command | What it does |
|---|---|
| `generate.py` | Simulates 100,000 runs and writes 100 Parquet shards |
| `verify.py` | Checks every shard, hash, run boundary and split |
| `smoke_test.py` | Trains on a tiny sample to prove the pipeline works |
| `train.py` | Trains the full model and writes weights and metrics |
| `baselines.py` | Scores simple rules on the same test windows |

`generate.py` refuses to write into a folder that already holds data. Use a new folder or move the old one.

Full training is meant for a GPU. On the Kaggle GPU used for the published model, each epoch took about 30 seconds.
