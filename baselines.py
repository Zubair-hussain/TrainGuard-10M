"""Trivial and single-feature baselines, scored on the same test windows as the model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from generate import FEATURES, TARGETS


def last_steps(root, split):
    """Return features, labels and next-GPU target at the last step of every window."""
    paths = sorted((Path(root) / 'data' / split).glob('*.parquet'))
    if not paths:
        raise ValueError(f'Missing partition: {split}')
    xs, ys, gs = [], [], []
    for path in paths:
        table = pq.read_table(path, columns=FEATURES + TARGETS + ['step', 'next_gpu_utilization'])
        step = table['step'].to_numpy()
        # Matches train.py: windows end at steps 15, 31, 47, 63, 79 and 95.
        keep = (step < 96) & (step % 16 == 15)
        xs.append(np.stack([table[k].to_numpy()[keep] for k in FEATURES], axis=1))
        ys.append(np.stack([table[k].to_numpy()[keep] for k in TARGETS], axis=1).astype(bool))
        gs.append(table['next_gpu_utilization'].to_numpy()[keep])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)


def scores(pred, truth):
    tp = int((pred & truth).sum())
    wrong = int((pred != truth).sum())
    return dict(f1=2 * tp / max(2 * tp + wrong, 1), accuracy=1 - wrong / len(truth))


def fit_threshold(x, truth):
    """Pick the feature, direction and cutoff with the best F1 on the given split."""
    best = (-1.0, 0, 'above', 0.0)
    for j in range(x.shape[1]):
        for cut in np.unique(np.quantile(x[:, j], np.linspace(0, 1, 201))):
            for side in ('above', 'below'):
                pred = x[:, j] >= cut if side == 'above' else x[:, j] <= cut
                f1 = scores(pred, truth)['f1']
                if f1 > best[0]:
                    best = (f1, j, side, float(cut))
    return best[1:]


def run(root):
    vx, vy, vg = last_steps(root, 'validation')
    x, y, g = last_steps(root, 'test')
    result = dict(windows=len(x), classification={}, next_gpu_utilization_mae={})
    for i, name in enumerate(TARGETS):
        truth = y[:, i]
        # Rule is chosen on validation and scored once on test.
        j, side, cut = fit_threshold(vx, vy[:, i])
        pred = x[:, j] >= cut if side == 'above' else x[:, j] <= cut
        result['classification'][name] = dict(
            positive_rate=float(truth.mean()),
            always_positive=scores(np.ones_like(truth), truth),
            always_negative=scores(np.zeros_like(truth), truth),
            single_feature_threshold=dict(feature=FEATURES[j], side=side, cutoff=cut, **scores(pred, truth)))
    gpu = x[:, FEATURES.index('gpu_utilization')]
    result['next_gpu_utilization_mae'] = dict(
        validation_median=float(np.abs(g - np.median(vg)).mean()),
        persistence=float(np.abs(g - gpu).mean()))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--out', default='results/baselines.json')
    a = p.parse_args()
    report = run(a.data)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
