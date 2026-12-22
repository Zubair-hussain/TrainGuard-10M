---
title: Frequently asked questions
description: Answers about TrainGuard-10M, including whether the data is real, its license, size, commercial use and how accurate the model is.
---
# Frequently asked questions

## Is TrainGuard-10M real training data?

No. Every row comes from the simulator in `generate.py`.

## What can I use it for?

Learning, testing pipelines, comparing sequence models, and studying imbalance and leakage. It cannot show that a tool works on real clusters.

## Can I use it commercially?

Yes. Code, data and weights use the Apache-2.0 license. Keep the license and notices when you redistribute them.

## How large is the download?

About 438 MB, as 100 compressed Parquet files.

## Why is the data not in the GitHub repository?

Large binary files make a Git repository slow to clone. The data is on [Hugging Face](https://huggingface.co/datasets/zubairH123/TrainGuard-10M) and [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m), or you can generate it.

## Can the model predict CUDA out-of-memory errors on my GPU?

It has not been tested on real GPUs. It predicts simulated OOM events with F1 0.934, which does not carry over automatically.

## Why is the anomaly score perfect?

The simulator adds spikes with a simple, clean rule. Real anomalies are messier.

## Do I need a GPU?

No for loading data, generating it or running the model. A GPU is recommended for full training.

## How do I cite it?

Use the **Cite this repository** button on GitHub, or see [References](references.md#cite-trainguard-10m).
