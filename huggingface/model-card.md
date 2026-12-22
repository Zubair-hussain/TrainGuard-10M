---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: tabular-classification
datasets:
- zubairH123/TrainGuard-10M
metrics:
- f1
- accuracy
- mae
tags:
- synthetic
- training-telemetry
- failure-prediction
- anomaly-detection
- out-of-memory
- gpu-utilization
- time-series
- gru
- mlops
---
# TrainGuard-v1: ML training failure, OOM and anomaly prediction

![TrainGuard-10M cover](https://zubair-hussain.github.io/TrainGuard-10M/cover.png)

**[Read the full documentation](https://zubair-hussain.github.io/TrainGuard-10M/)** · [GitHub](https://github.com/Zubair-hussain/TrainGuard-10M) · [Dataset](https://huggingface.co/datasets/zubairH123/TrainGuard-10M) · [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/trainguard-10m)

Created and maintained by [Zubair Hussain](https://zubairhussain.xyz).

TrainGuard-v1 is a **1,484,293-parameter** PyTorch temporal model trained on
[TrainGuard-10M](https://huggingface.co/datasets/zubairH123/TrainGuard-10M).
Architecture: `Conv1d(8 → 128) + GELU + 2-layer GRU(128 → 384) + Linear(384 → 5)`.

Conv1d + GRU trained on TrainGuard-10M synthetic telemetry.
Simulation results do not establish performance on real training runs.

## Output labels

The configuration exposes labels `0 FAILURE_NEXT_10`, `1 OOM_NEXT_10`,
`2 ANOMALY`, `3 REPRODUCIBLE`, and `4 NEXT_GPU_UTILIZATION`. Apply sigmoid to
the first four classification logits; the fifth output is a regression value.

## Files

- `model.safetensors`: exported 5.9 MB weights
- `model.py`: model architecture
- `config.json`: feature order, normalization, outputs, parameter count
- `metrics.json`: held-out test metrics and validation history
- `LICENSE`: Apache-2.0

Load model.py TrainGuard with safetensors.torch.load_file; normalize feature
windows using config.json mean/std. Input shape [batch,16,8]. First four outputs
are classification logits; fifth is next-step GPU utilization.

Measured held-out test results:
```json
{
  "loss": 0.15320629100402197,
  "windows": 60000,
  "gpu_mae": 0.07989717667897542,
  "f1": {
    "failure_next_10": 0.9577464788732394,
    "oom_next_10": 0.93373236425823,
    "anomaly": 1.0,
    "reproducible": 0.8217287503679236
  },
  "accuracy": {
    "failure_next_10": 0.997,
    "oom_next_10": 0.9974166666666666,
    "anomaly": 1.0,
    "reproducible": 0.72745
  }
}
```

## Loading and inference

Install `torch`, `numpy`, and `safetensors`, then run:

```python
import json, numpy as np, torch
from safetensors.torch import load_file
from model import TrainGuard
cfg = json.load(open("config.json"))
model = TrainGuard().eval()
model.load_state_dict(load_file("model.safetensors"))
x = np.zeros((1, cfg["window"], len(cfg["features"])), dtype="float32")
x = (x - np.asarray(cfg["mean"], dtype="float32")) / np.asarray(cfg["std"], dtype="float32")
with torch.no_grad(): output = model(torch.from_numpy(x))
classification_probabilities = output[:, :4].sigmoid()
next_gpu_utilization = output[:, 4]
```

Input shape is `[batch, 16, 8]`, with features in `config.json` order. Use only
the eight feature columns; exclude `run_id`, `step`, `source`, and targets.

## Comparison with simple baselines

| Task | TrainGuard-v1 | Best simple baseline |
|---|---:|---:|
| Failure in next 10 steps (F1) | 0.958 | 0.330 |
| OOM in next 10 steps (F1) | 0.934 | 0.300 |
| Gradient anomaly (F1) | 1.000 | 0.542 |
| Reproducibility (F1) | 0.822 | 0.831 |
| Next-step GPU utilization (MAE, lower is better) | 0.080 | 0.104 |

The model does not beat the baseline on reproducibility, because that label is
mostly random by design. [How the baselines work](https://zubair-hussain.github.io/TrainGuard-10M/baselines/).

## Evaluation and limitations

The test split contains 60,000 windows from held-out simulated runs. Test F1:
failure `0.9577`, OOM `0.9337`, anomaly `1.0000`, reproducibility `0.8217`.
Next-step GPU utilization MAE is `0.0799`. Exact metrics are in `metrics.json`.
This is entirely synthetic data; scores can reflect simulator structure and do
not establish performance on real training runs. Validate on real telemetry.
