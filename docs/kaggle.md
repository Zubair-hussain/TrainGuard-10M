---
title: Train on Kaggle
description: Train the TrainGuard model on a free Kaggle GPU, export SafeTensors weights and collect the results automatically.
---
# Train on Kaggle

The [public notebook](https://www.kaggle.com/code/zubairhussain786/trainguard-10m-training-and-hugging-face-export) downloads the dataset, trains for 10 epochs, scores the test split and exports the weights.

## In the browser

1. Open the notebook and choose **Copy & Edit**.
2. Turn on a GPU and Internet access.
3. Run all cells.

To upload directly to Hugging Face, add a Kaggle Secret named `HF_TOKEN` with write access. Without it, the files stay in the notebook output.

## From the command line

Set up [Kaggle credentials](https://github.com/Kaggle/kaggle-cli), then:

```bash
python prepare_notebook.py --username YOUR_KAGGLE_USERNAME
python publish.py kaggle-train --username YOUR_KAGGLE_USERNAME
python watch_training.py --username YOUR_KAGGLE_USERNAME
```

`watch_training.py` checks every 30 seconds for up to eight hours. When training finishes, it downloads the export and publishes it with your local Hugging Face login. Keep the computer on. To do that step yourself, run:

```bash
python collect_model.py --username YOUR_KAGGLE_USERNAME
```

## Update the dataset page

The page text, tags, cover image and column descriptions live in `kaggle/dataset/`:

```bash
python kaggle_metadata.py
cd kaggle/dataset
kaggle datasets metadata --update -p . zubairhussain786/trainguard-10m
```

Run it from inside the folder: Kaggle's client fails on Windows when the path contains a forward slash.

!!! warning "This clears column descriptions"
    The command updates everything except column descriptions, and it removes any already on the page. Add them again on the website afterwards: open `data/train/part-00000.parquet` in the Data Explorer, show all 17 columns, and choose **Edit file description**. Describing one file was enough to clear Kaggle's reminder.

Use at most 5 tags. With 6, the page shows them all but the usability score counts none.

### Fields set on the website

These are not in `dataset-metadata.json`. Edit them on the dataset page:

| Field | Value |
|---|---|
| Temporal coverage | 12/21/2026 to 12/21/2026, the date the data was generated |
| Geospatial coverage | Worldwide, because simulated data has no real location |
| Collection methodology | How `generate.py` simulates the runs. See [Dataset](dataset.md) |
| Citations | [References and citation](references.md), and [Cho et al. (2014)](https://arxiv.org/abs/1406.1078) for the GRU |

If you fork the project, change the dataset name in `kaggle_metadata.py` and in this command.

## Keep the notebook in sync

`prepare_notebook.py` copies the source files into the notebook. Run it again after changing `generate.py`, `model.py`, `train.py` or `LICENSE`.
