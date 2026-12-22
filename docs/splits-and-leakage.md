---
title: Data splits and leakage prevention
description: How TrainGuard-10M avoids data leakage in time series with run-level 80/10/10 splits, train-only normalization and a held-out test set.
---
# Data splits and leakage prevention

Data leakage happens when information unavailable at prediction time reaches the model during training. It makes scores look better than they are.

## How this project prevents it

| Risk | Safeguard |
|---|---|
| Neighbouring steps of one run in both train and test | Whole runs are assigned to one split |
| Test statistics used in preprocessing | Mean and standard deviation use training rows only |
| Tuning on the test set | Validation loss picks the checkpoint; test is scored once afterwards |
| Windows mixing two runs | Windows are cut inside each 100-step run |
| Answers among the inputs | Only the eight feature columns are used |

## Why random row splits are wrong here

Adjacent steps are strongly related, and `reproducible` is constant across a run. A random row split would put parts of the same run on both sides, letting a model recognize runs instead of learning patterns.

## What the safeguards do not fix

Train and test come from the same simulator with the same settings. The test set measures performance on new runs from that simulator only. It says nothing about distribution shift.

See Kaufman et al. and Kapoor and Narayanan in the [references](references.md).
