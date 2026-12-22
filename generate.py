"""Deterministic synthetic telemetry, partitioned by complete training run."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FEATURES = ['loss', 'gradient_norm', 'gpu_memory_fraction', 'gpu_utilization',
            'cpu_utilization', 'step_seconds', 'learning_rate', 'loss_delta']
TARGETS = ['failure_next_10', 'oom_next_10', 'anomaly', 'reproducible']

def generate(out, runs=100_000, seed=42):
    out = Path(out)
    if (out / 'manifest.json').exists() or list(out.glob('data/**/*.parquet')):
        raise FileExistsError('Use a fresh output directory to avoid mixing generations')
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(rows=runs * 100, runs=runs, steps_per_run=100, seed=seed,
                    provenance='entirely synthetic simulation; no measured training runs',
                    features=FEATURES, classification_targets=TARGETS, shards=[])
    counts = {k: 0 for k in TARGETS}
    for start in range(0, runs, 1000):
        n = min(1000, runs-start)
        rng = np.random.default_rng(np.random.SeedSequence([seed, start]))
        t = np.broadcast_to(np.arange(100), (n, 100))
        risky = rng.random((n, 1)) < .35
        event = np.where(risky, rng.integers(30, 111, (n, 1)), 200)
        oom = rng.random((n, 1)) < .55
        progress = np.clip((t - event + 25) / 25, 0, 1)
        noise = lambda scale: rng.normal(0, scale, (n, 100))
        lr = np.broadcast_to(rng.uniform(.0001, .01, (n, 1)), (n, 100))
        loss = np.maximum(.01, 2*np.exp(-t/40) + progress*(~oom)*3 + noise(.08))
        grad = np.maximum(.01, 1 + progress*(~oom)*6 + noise(.2))
        mem = np.clip(rng.uniform(.25, .6, (n, 1)) + .15*t/100 + progress*oom*.5 + noise(.03), 0, 1)
        gpu = np.clip(.7 - progress*.25 + noise(.1), 0, 1)
        cpu = np.clip(.45 + noise(.12), 0, 1)
        seconds = np.maximum(.01, .1 + mem*.12 + progress*.15 + noise(.02))
        anomaly = (rng.random((n, 100)) < .025)
        grad += anomaly * rng.uniform(3, 8, (n, 100))
        future = ((event > t) & (event <= t+10)).astype('int8')
        repro = np.broadcast_to((rng.random((n, 1)) < np.where(risky, .45, .85)), (n, 100))
        arrays = [loss, grad, mem, gpu, cpu, seconds, lr, np.diff(loss, axis=1, prepend=loss[:, :1])]
        cols = {k: v.astype('float32').ravel() for k, v in zip(FEATURES, arrays)}
        cols.update(run_id=np.repeat(np.arange(start, start+n, dtype='int64'), 100),
                    step=t.astype('int16').ravel(), source=['synthetic']*(n*100))
        labels = [future, future*oom, anomaly, repro]
        for k, v in zip(TARGETS, labels):
            cols[k] = v.astype('int8').ravel()
            counts[k] += int(np.sum(v))
        cols['next_gpu_utilization'] = np.concatenate([gpu[:, 1:], gpu[:, -1:]], axis=1).astype('float32').ravel()
        # Whole runs stay in one partition. Last step has no observed next-step target.
        cols['next_gpu_valid'] = (t < 99).ravel()
        fraction = start / runs
        split = 'train' if fraction < .8 else 'validation' if fraction < .9 else 'test'
        path = out / 'data' / split / f'part-{start//1000:05d}.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), path, compression='zstd')
        manifest['shards'].append(dict(path=path.relative_to(out).as_posix(), rows=n*100,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'{start+n:,}/{runs:,} runs', flush=True)
    manifest['positive_counts'] = counts
    manifest['bytes'] = sum((out/s['path']).stat().st_size for s in manifest['shards'])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'README.md').write_text('''---
license: apache-2.0
task_categories:
- tabular-classification
- time-series-forecasting
tags:
- synthetic
- training-telemetry
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train/*.parquet
  - split: validation
    path: data/validation/*.parquet
  - split: test
    path: data/test/*.parquet
---
# TrainGuard-10M

10,000,000 synthetic telemetry rows from 100,000 simulated runs of 100 steps.
This is a simulation benchmark, not real hardware telemetry or evidence of production reliability.
Independent seeded run groups form 80/10/10 train/validation/test splits.
See manifest.json for actual counts, SHA256 hashes, schema and seed.

Targets: failure and OOM in the next 10 steps; current injected anomaly;
simulated run reproducibility; next-step GPU utilization (last step masked).
Events after the recorded run can be future labels within the 10-step horizon.
No records after an event are presented as real surviving training runs: these
are counterfactual simulated trajectories. Reproducibility is a noisy simulated
run attribute, not a measured repeat experiment. Some targets share simulator
causes with observed features; high scores may reflect learning simulator rules.
No claim of generalization to real training runs is made.

Rows are ordered by run_id then step. Never split rows from one run across partitions.
Use only current/past feature columns, never targets, source, step or run_id as inputs.
Generation code is included in generate.py. Original synthetic data: Apache-2.0.
''', encoding='utf-8')
    return manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data')
    p.add_argument('--runs', type=int, default=100_000)
    a = p.parse_args()
    if a.runs < 10_000 or a.runs % 10_000:
        p.error('runs must be a positive multiple of 10,000 for exact 80/10/10 splits')
    generate(a.out, a.runs)
