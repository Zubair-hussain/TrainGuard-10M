---
title: Dataset verification
description: How verify.py checks all 10 million TrainGuard rows using SHA-256 hashes, run boundary checks, label validation and split counts.
---
# Dataset verification

Run this before training or publishing:

```bash
python verify.py
```

It reads every shard in `data/` and stops at the first problem.

| Check | Catches |
|---|---|
| SHA-256 of each file matches the manifest | Corrupted or altered shards |
| Row counts match | Truncated files |
| `run_id` is consecutive, with 100 steps each | Missing, repeated or split runs |
| Features are finite | NaN and infinity |
| Labels are only 0 or 1 | Bad encoding |
| OOM implies failure | Inconsistent labels |
| Positive counts match the manifest | Changed labels |
| Splits are exactly 8M / 1M / 1M | Wrong partitions |

Expected output:

```json
{
  "verified_rows": 10000000,
  "split_rows": {"train": 8000000, "validation": 1000000, "test": 1000000},
  "bytes": 438423011,
  "positive_counts": {
    "failure_next_10": 325220,
    "oom_next_10": 177582,
    "anomaly": 249616,
    "reproducible": 7100700
  }
}
```

The published hashes are in [`results/dataset-manifest.json`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/results/dataset-manifest.json).

`verify.py` expects the full dataset, so it rejects smaller test generations. It also uses `assert`; do not run it with `python -O`, which disables those checks.
