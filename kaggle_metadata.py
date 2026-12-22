"""Build the Kaggle dataset page: tags, description, and file and column descriptions."""
import json
from pathlib import Path

FOLDER = Path('kaggle/dataset')
DOCS = 'https://zubair-hussain.github.io/TrainGuard-10M/'

# Same order as the Parquet files.
COLUMNS = [
    ('loss', 'numeric', 'Simulated training loss, at least 0.01.'),
    ('gradient_norm', 'numeric', 'Simulated size of the gradient vector. Rises before divergence and jumps on anomalies.'),
    ('gpu_memory_fraction', 'numeric', 'Share of GPU memory in use, 0 to 1. Rises before out-of-memory events.'),
    ('gpu_utilization', 'numeric', 'Share of time the GPU is busy, 0 to 1.'),
    ('cpu_utilization', 'numeric', 'Share of CPU in use, 0 to 1. Random noise in this simulator.'),
    ('step_seconds', 'numeric', 'Duration of the training step in seconds.'),
    ('learning_rate', 'numeric', 'Optimizer learning rate, constant within a run.'),
    ('loss_delta', 'numeric', 'Loss minus the previous step\'s loss. Zero at step 0.'),
    ('run_id', 'numeric', 'Simulated training run, 0 to 99999. Use it to group rows, not as a model input.'),
    ('step', 'numeric', 'Training step within the run, 0 to 99. Not a model input.'),
    ('source', 'string', 'Always "synthetic". Not a model input.'),
    ('failure_next_10', 'numeric', 'Target: 1 if a failure happens in the next 10 steps, otherwise 0.'),
    ('oom_next_10', 'numeric', 'Target: 1 if an out-of-memory failure happens in the next 10 steps, otherwise 0.'),
    ('anomaly', 'numeric', 'Target: 1 if a gradient spike was injected at this step, otherwise 0.'),
    ('reproducible', 'numeric', 'Target: simulated run-level reproducibility label, 0 or 1. Mostly random by design.'),
    ('next_gpu_utilization', 'numeric', 'Target: GPU utilization at the next step. Ignore it where next_gpu_valid is false.'),
    ('next_gpu_valid', 'boolean', 'False at step 99, which has no next step.'),
]

FILES = {
    'README.md': 'Dataset card: contents, targets, splits and limitations.',
    'LICENSE': 'Apache License 2.0.',
    'manifest.json': 'Row counts, seed, class counts and the SHA-256 hash of every Parquet file.',
    'generate.py': 'Simulator that produced the dataset.',
    'model.py': 'PyTorch definition of the TrainGuard-v1 Conv1d + GRU model.',
    'train.py': 'Training, evaluation and export code.',
    'requirements.txt': 'Python packages needed to run the code.',
    'training/trainguard.ipynb': 'Notebook that trains TrainGuard-v1 on this dataset.',
    'notebooks/train_export_model.ipynb': 'Notebook that trains and exports TrainGuard-v1.',
}

COLUMN_TABLE = '\n'.join(f'| `{name}` | {text} |' for name, _, text in COLUMNS)

DESCRIPTION = f'''# TrainGuard-10M: synthetic ML training telemetry

**10 million rows of machine learning training telemetry for failure prediction, out-of-memory (OOM) prediction, anomaly detection and GPU utilization forecasting.**

Created and maintained by [Zubair Hussain](https://zubairhussain.xyz).

**[Read the full documentation]({DOCS})** | [GitHub code](https://github.com/Zubair-hussain/TrainGuard-10M) | [Trained PyTorch model](https://huggingface.co/zubairH123/TrainGuard-v1) | [Hugging Face dataset](https://huggingface.co/datasets/zubairH123/TrainGuard-10M)

> All data is simulated. It is not real hardware telemetry, and scores do not show performance on real training jobs.

## What is inside

- 100,000 simulated training runs of 100 steps each
- 8 telemetry features: loss, gradient norm, GPU memory, GPU utilization, CPU utilization, step time, learning rate and loss change
- 4 classification targets and 1 regression target
- 100 Parquet files, split 80/10/10 into train, validation and test by whole run

## Targets

| Column | Task | Positive rows |
|---|---|---:|
| `failure_next_10` | Failure prediction, 10 steps ahead | 3.25% |
| `oom_next_10` | OOM prediction, 10 steps ahead | 1.78% |
| `anomaly` | Gradient anomaly detection | 2.50% |
| `reproducible` | Run-level classification | 71.01% |
| `next_gpu_utilization` | GPU utilization forecasting | n/a |

## Column guide

| Column | Meaning |
|---|---|
{COLUMN_TABLE}

## Model results

TrainGuard-v1 (Conv1d + GRU, 1,484,293 parameters) on 60,000 held-out test windows:

| Task | TrainGuard-v1 | Best simple baseline |
|---|---:|---:|
| Failure (F1) | 0.958 | 0.330 |
| OOM (F1) | 0.934 | 0.300 |
| Anomaly (F1) | 1.000 | 0.542 |
| Reproducibility (F1) | 0.822 | 0.831 |
| Next GPU utilization (MAE, lower is better) | 0.080 | 0.104 |

The model does not beat the baseline on reproducibility, because that label is mostly random by design.

## How to use it correctly

- Keep the provided splits. Rows from one run must never appear in two splits.
- Use only the 8 feature columns as inputs, never `run_id`, `step`, `source` or a target.
- Report F1, not only accuracy. Failures are rare.
- Rows after a failure are counterfactual: a real run would have stopped.

## License

Apache-2.0.
'''


def build():
    schema = dict(fields=[dict(name=n, type=t, description=d) for n, t, d in COLUMNS])
    resources = [dict(path=p, description=d) for p, d in FILES.items()]
    for i in range(100):
        split = 'train' if i < 80 else 'validation' if i < 90 else 'test'
        resources.append(dict(
            path=f'data/{split}/part-{i:05d}.parquet',
            description=f'{split.capitalize()} split: runs {i * 1000} to {i * 1000 + 999}, 100 steps each.',
            schema=schema))
    return dict(
        id='zubairhussain786/trainguard-10m',
        title='TrainGuard-10M Synthetic Training Telemetry',
        subtitle='10M rows for ML failure, OOM and anomaly prediction with GPU metrics',
        description=DESCRIPTION,
        # Kaggle allows 5 tags. A sixth is shown but loses the tag score.
        keywords=['tabular', 'time series analysis', 'classification', 'deep learning', 'gpu'],
        licenses=[dict(name='apache-2.0')],
        expectedUpdateFrequency='never',
        userSpecifiedSources=f'Generated by the TrainGuard simulator (generate.py) by Zubair Hussain (https://zubairhussain.xyz). Documentation: {DOCS} '
                             'Source code: https://github.com/Zubair-hussain/TrainGuard-10M',
        resources=resources)


if __name__ == '__main__':
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / 'dataset-metadata.json'
    # ASCII output, because Kaggle's client reads this file with the system encoding.
    path.write_text(json.dumps(build(), indent=1) + '\n', encoding='ascii')
    print(f'Wrote {path}')
