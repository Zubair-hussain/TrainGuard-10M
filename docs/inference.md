---
title: Inference guide
description: Load TrainGuard-v1 SafeTensors weights from Hugging Face and predict training failure, OOM risk and GPU utilization in PyTorch.
---
# Inference guide

Install the packages:

```bash
pip install torch numpy safetensors huggingface_hub
```

Run this from the repository folder, so that `model.py` can be imported:

```python
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from model import TrainGuard

REPO = "zubairH123/TrainGuard-v1"
with open(hf_hub_download(REPO, "config.json"), encoding="utf-8") as f:
    config = json.load(f)
model = TrainGuard().eval()
model.load_state_dict(load_file(hf_hub_download(REPO, "model.safetensors")))

# Replace with your 16 most recent steps, oldest first, in config["features"] order.
window = np.tile(np.array(config["mean"]), (config["window"], 1))

x = (window - np.array(config["mean"])) / np.array(config["std"])
with torch.no_grad():
    output = model(torch.tensor(x, dtype=torch.float32).unsqueeze(0))[0]

scores = dict(zip(config["targets"][:4], output[:4].sigmoid().tolist()))
print(scores)
print("next GPU utilization:", output[4].item())
```

## Common mistakes

| Mistake | Result |
|---|---|
| Skipping normalization | Meaningless scores |
| Changing the feature order | Meaningless scores, with no error |
| Using percentages such as 85 instead of 0.85 | Inputs far outside the training range |
| Applying a sigmoid to the fifth output | Wrong GPU utilization |

Scores are not calibrated probabilities. The model has only seen simulated data, so do not let it stop real jobs.
