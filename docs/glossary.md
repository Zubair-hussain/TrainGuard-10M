---
title: Glossary of machine learning terms
description: Plain-language definitions of ML training telemetry terms such as gradient norm, OOM, GRU, data leakage, F1 score, MAE and calibration.
---
# Glossary

## Training and telemetry

**Telemetry**
:   Measurements recorded while a system runs, such as loss or memory use.

**Training run**
:   One complete attempt to train a model, made of many steps.

**Step**
:   One optimizer update. This dataset has one row per step.

**Loss**
:   A number measuring how wrong the model is. Training tries to reduce it.

**Gradient norm**
:   The length of the vector of all gradients. Very large values often signal instability.

**Divergence**
:   Training becomes unstable and loss grows instead of falling.

**Out-of-memory (OOM)**
:   A process needs more memory than the device has, and usually crashes.

**GPU utilization**
:   The share of time the GPU was doing work. High utilization does not prove efficient use.

**Learning rate**
:   How far the optimizer moves the weights on each step.

## Model

**Conv1d**
:   A layer that slides small filters along a sequence to find local patterns.

**GRU (gated recurrent unit)**
:   A recurrent layer with gates that decide what to remember across time steps.

**GELU**
:   A smooth activation function, used here after the convolution.

**Logit**
:   A raw classification output. A sigmoid turns it into a value from 0 to 1.

**Multi-task learning**
:   Training one model to predict several targets together.

**AdamW**
:   The Adam optimizer with weight decay applied separately from the gradient update.

**Gradient clipping**
:   Scaling gradients down when their norm passes a limit.

**SafeTensors**
:   A file format for model weights that does not run code when loaded, unlike Python pickle.

## Data

**Synthetic data**
:   Data produced by a program instead of measured in the real world.

**Window**
:   A fixed number of consecutive steps used as one model input. Here it is 16.

**Prediction horizon**
:   How far ahead a target looks. Here it is 10 steps for failure and OOM.

**Data leakage**
:   Information unavailable at prediction time reaching the model during training.

**Class imbalance**
:   One class is much more common than another, which makes accuracy misleading.

**Counterfactual row**
:   Here, a simulated step after an event, when a real run would have stopped.

**Distribution shift**
:   Data in use differs from training data, which often reduces performance.

## Evaluation

**Precision**
:   Of the positive predictions, the share that were right.

**Recall**
:   Of the real positives, the share that were found.

**F1 score**
:   The harmonic mean of precision and recall: \(2PR / (P + R)\).

**Accuracy**
:   The share of all predictions that were right.

**MAE (mean absolute error)**
:   The average size of the error, in the target's own unit.

**Baseline**
:   A simple method that a model should beat to be useful.

**Calibration**
:   Whether predicted probabilities match real frequencies.

**Validation set**
:   Data used to make choices during development.

**Test set**
:   Data kept aside for the final score.
