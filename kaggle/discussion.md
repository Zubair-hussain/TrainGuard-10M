# Can you beat 0.958 F1 on training failure prediction?

I made TrainGuard-10M to practise predicting problems in ML training runs: failures, out-of-memory (OOM) events and gradient anomalies. It has 10 million rows from 100,000 simulated runs. All of it is synthetic.

**Scores to beat on the test split**

| Task | TrainGuard-v1 (Conv1d + GRU, 1.48M parameters) | Simple baseline |
|---|---:|---:|
| Failure in next 10 steps (F1) | 0.958 | 0.330 |
| OOM in next 10 steps (F1) | 0.934 | 0.300 |
| Gradient anomaly (F1) | 1.000 | 0.542 |
| Reproducibility (F1) | 0.822 | 0.831 |
| Next-step GPU utilization (MAE, lower is better) | 0.080 | 0.104 |

My model loses to the baseline on reproducibility, because that label is mostly random by design.

**Questions for you**

1. Can gradient-boosted trees on window statistics match the GRU?
2. How small can a model be and still reach 0.95 F1 on failure prediction?
3. Which real failure types should the next version simulate? Slow data loading, network faults, sudden crashes?
4. Do you know of public, real training telemetry that could test this properly?

**To keep results comparable:** use the provided splits, choose settings on validation, score the test split once, and never use `run_id`, `step` or `source` as inputs.

Documentation: https://zubair-hussain.github.io/TrainGuard-10M/
Code: https://github.com/Zubair-hussain/TrainGuard-10M

Corrections and criticism are welcome.
