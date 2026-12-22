"""Train on a tiny dataset, then reload the export and reproduce its test score."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from safetensors.torch import load_file

from baselines import run
from generate import generate
from model import TrainGuard
from train import evaluate, train


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    base = tmp_path_factory.mktemp('tiny')
    generate(base / 'full', runs=10_000)
    for split in ('train', 'validation', 'test'):
        source = sorted((base / 'full' / 'data' / split).glob('*.parquet'))[0]
        target = base / 'small' / 'data' / split / 'part.parquet'
        target.parent.mkdir(parents=True)
        pq.write_table(pq.read_table(source).slice(0, 5000), target)
    return base / 'small'


def test_train_export_reload(tiny, tmp_path):
    metrics = train(tiny, tmp_path, epochs=1)
    assert metrics['windows'] == 300
    config = json.loads((tmp_path / 'config.json').read_text())
    model = TrainGuard()
    model.load_state_dict(load_file(str(tmp_path / 'model.safetensors')))
    # The export must score the same when loaded fresh; CPU and GPU may round differently.
    again = evaluate(model, tiny, 'test', np.array(config['mean']), np.array(config['std']), 'cpu')
    assert again['loss'] == pytest.approx(metrics['loss'], rel=1e-3)


def test_baselines(tiny):
    report = run(tiny)
    assert report['windows'] == 300
    for row in report['classification'].values():
        assert row['always_positive']['accuracy'] == pytest.approx(row['positive_rate'])
