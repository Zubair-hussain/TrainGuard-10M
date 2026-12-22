---
title: Model architecture (Conv1d + GRU)
description: Inside TrainGuard-v1, a 1.48 million parameter PyTorch Conv1d and two-layer GRU network for multi-task time series prediction.
---
# Model architecture

TrainGuard-v1 is a multi-task sequence model defined in [`model.py`](https://github.com/Zubair-hussain/TrainGuard-10M/blob/main/model.py).

```mermaid
flowchart LR
  A["Window<br/>16 steps × 8 features"] --> B["Conv1d 8→128<br/>kernel 3 + GELU"]
  B --> C["GRU, 2 layers<br/>hidden size 384"]
  C --> D["Last step"]
  D --> E["Linear 384→5"]
  E --> F["4 class logits"]
  E --> G["Next GPU utilization"]
```

## Layers

| Layer | Output shape | Parameters |
|---|---|---:|
| Conv1d, kernel 3, padding 1 | `[batch, 128, 16]` | 3,200 |
| GRU layer 1 | `[batch, 16, 384]` | 592,128 |
| GRU layer 2 | `[batch, 16, 384]` | 887,040 |
| Linear | `[batch, 5]` | 1,925 |
| **Total** | | **1,484,293** |

## Why these parts

- **Convolution** combines neighbouring steps, which helps with short patterns such as spikes.
- **GRU** carries information across the window, which helps with slow trends such as rising memory.
- **One shared output layer** predicts all five targets from the same representation.

The convolution looks one step either side, but only inside the window. The prediction uses the last step, so no input comes from after \(t\).

## Outputs

The first four values are logits; apply a sigmoid to get scores from 0 to 1. The fifth is GPU utilization in its original unit, with no sigmoid.
