---
title: Dataset card
description: Structure, schema, size, splits and class balance of TrainGuard-10M, a 10 million row synthetic machine learning telemetry dataset in Parquet.
---
# Dataset card

| Property | Value |
|---|---|
| Rows | 10,000,000 |
| Simulated runs | 100,000 |
| Steps per run | 100 |
| Format | 100 Parquet shards, Zstandard compression |
| Size | 438,423,011 bytes (about 438 MB) |
| Seed | 42 |
| License | Apache-2.0 |
| Provenance | Entirely synthetic |

## Splits

| Split | Runs | Rows | Shards |
|---|---:|---:|---|
| train | 80,000 | 8,000,000 | 00000–00079 |
| validation | 10,000 | 1,000,000 | 00080–00089 |
| test | 10,000 | 1,000,000 | 00090–00099 |

Each run belongs to exactly one split. See [Splits and leakage](splits-and-leakage.md).

## Columns

| Column | Type | Role |
|---|---|---|
| `run_id` | int64 | Identifier; never a model input |
| `step` | int16 | Position 0–99; never a model input |
| `source` | string | Always `synthetic`; never a model input |
| Eight telemetry columns | float32 | [Features](features.md) |
| Four label columns | int8 | [Classification targets](targets.md) |
| `next_gpu_utilization` | float32 | Regression target |
| `next_gpu_valid` | bool | False at step 99, which has no next step |

Rows are sorted by `run_id`, then `step`.

## Class balance

| Target | Positive rows | Rate |
|---|---:|---:|
| `failure_next_10` | 325,220 | 3.25% |
| `oom_next_10` | 177,582 | 1.78% |
| `anomaly` | 249,616 | 2.50% |
| `reproducible` | 7,100,700 | 71.01% |

The first three are rare, so accuracy alone is misleading. A rule that always answers "no failure" is over 96% accurate and finds nothing.

## Intended use

Good uses: teaching, testing data pipelines, comparing sequence models, and studying leakage and class imbalance. Do not use it as evidence that a monitoring system works on real hardware.
