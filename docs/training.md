---
title: Training procedure
description: How TrainGuard-v1 is trained in PyTorch with AdamW, gradient clipping, streaming Parquet shards and validation-based checkpoint selection.
---
# Training procedure

```bash
python train.py --data data --out model --epochs 10
```

## Settings

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 3e-4 |
| Batch size | 512 windows |
| Epochs | 10 |
| Gradient clipping | Global norm 1.0 |
| Loss | Binary cross-entropy + mean squared error, equal weight |
| Checkpoint rule | Lowest validation loss |
| Seed | 42 |

## Windows

Each 100-step run gives six non-overlapping 16-step windows from steps 0–95. The last four steps are not used.

| Split | Windows |
|---|---:|
| train | 480,000 |
| validation | 60,000 |
| test | 60,000 |

Sample counts are therefore windows, not the 10 million rows.

## Steps

1. Stream the training shards to compute each feature's mean and standard deviation.
2. Each epoch, shuffle the shard order and the windows inside each shard.
3. Score the validation split and save the weights if the loss improved.
4. Reload the best weights and score the test split once.

One shard is loaded at a time, so memory use stays small. Shuffling is local to a shard, not across the whole split.

## Outputs

`model.safetensors`, `config.json`, `metrics.json`, `model.py` and a model card.
