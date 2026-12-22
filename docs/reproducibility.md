---
title: Reproducibility guide
description: How to reproduce the TrainGuard-10M dataset and model results, what is deterministic, and what can vary between machines.
---
# Reproducibility guide

This page is about repeating the experiment. For the label named `reproducible`, see [Targets](targets.md).

| Step | Repeatable? | Notes |
|---|---|---|
| Data values | Yes, with the same NumPy random streams | Every shard is seeded from `[42, first run id]` |
| Shard file hashes | Not guaranteed | Another PyArrow version may write different bytes for the same values |
| Training on a GPU | Approximately | Seeds are set, but deterministic GPU kernels are not forced |
| Scoring the published weights | Yes, to rounding | Same data and weights give the same metrics |

The published weights were re-scored on a CPU after GPU training. All F1 and accuracy values were identical, and loss and MAE matched to at least six decimal places.

## Checklist

1. Generate the data or download it.
2. Run `verify.py` for local generation, or compare hashes with the manifest.
3. Train with 10 epochs.
4. Compare your `metrics.json` with [`results/metrics.json`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/results/metrics.json).

`publishing-lock.txt` records the exact package versions used for publishing. It does not include PyTorch and is not a training environment.
