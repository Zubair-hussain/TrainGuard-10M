---
title: Publish the dataset and model
description: Publish the TrainGuard dataset and SafeTensors model to Hugging Face and Kaggle without exposing access tokens.
---
# Publish the dataset and model

These commands create **public** pages on your own accounts.

| Command | Publishes |
|---|---|
| `python publish.py hf-dataset` | Dataset to Hugging Face |
| `python publish.py kaggle-dataset --username NAME` | Dataset to Kaggle |
| `python publish.py kaggle-train --username NAME` | Notebook to Kaggle, and starts training |
| `python collect_model.py --username NAME` | Finished model to Hugging Face |

The two dataset commands run `verify.py` first.

## Credentials

- Log in to Hugging Face with `hf auth login`.
- Follow the [Kaggle CLI guide](https://github.com/Kaggle/kaggle-cli) for Kaggle.
- Never write a token in source code, a notebook cell or a commit. If one leaks, revoke it at once; deleting the commit is not enough.

## If you fork the project

Two values point to the original account. Change `zubairH123` in `prepare_notebook.py` (where the notebook downloads data) and in `watch_training.py` (the link in the status file).
