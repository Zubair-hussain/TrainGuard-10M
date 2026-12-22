"""The simulator must be deterministic, keep runs whole and label them consistently."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from generate import FEATURES, TARGETS, generate


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp('data')
    return root, generate(root, runs=10_000)


def test_split_sizes(dataset):
    root, manifest = dataset
    rows = {s: sum(pq.read_metadata(p).num_rows for p in (root / 'data' / s).glob('*.parquet'))
            for s in ('train', 'validation', 'test')}
    assert rows == dict(train=800_000, validation=100_000, test=100_000)
    assert manifest['rows'] == 1_000_000
    assert json.loads((root / 'manifest.json').read_text()) == manifest


def test_runs_stay_in_one_split(dataset):
    root, _ = dataset
    ids = [set(np.concatenate([pq.read_table(p, columns=['run_id'])['run_id'].to_numpy()
                               for p in (root / 'data' / s).glob('*.parquet')]).tolist())
           for s in ('train', 'validation', 'test')]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(set.union(*ids)) == 10_000


def test_values_and_labels(dataset):
    root, _ = dataset
    table = pq.read_table(root / 'data' / 'test' / 'part-00009.parquet')
    for name in FEATURES:
        assert np.isfinite(table[name].to_numpy()).all()
    for name in TARGETS:
        assert set(np.unique(table[name].to_numpy())) <= {0, 1}
    assert (table['oom_next_10'].to_numpy() <= table['failure_next_10'].to_numpy()).all()
    gpu = table['gpu_utilization'].to_numpy().reshape(-1, 100)
    following = table['next_gpu_utilization'].to_numpy().reshape(-1, 100)
    assert np.array_equal(following[:, :-1], gpu[:, 1:])
    valid = table['next_gpu_valid'].to_numpy().reshape(-1, 100)
    assert valid[:, :-1].all() and not valid[:, -1].any()


def test_same_seed_gives_same_data(tmp_path):
    for name in ('a', 'b'):
        generate(tmp_path / name, runs=1000)
    first, second = (pq.read_table(next((tmp_path / n).glob('data/**/*.parquet'))) for n in ('a', 'b'))
    assert first.equals(second)


def test_refuses_to_overwrite(dataset):
    with pytest.raises(FileExistsError):
        generate(dataset[0], runs=10_000)
