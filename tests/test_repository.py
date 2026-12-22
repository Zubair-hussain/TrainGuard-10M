"""Published files must agree with each other."""
import json
from pathlib import Path

from kaggle_metadata import build

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding='utf-8')


def test_notebook_embeds_current_source():
    sources = [c['source'] for c in json.loads(read('kaggle/trainguard.ipynb'))['cells']]
    for name in ('generate.py', 'model.py', 'train.py', 'LICENSE'):
        assert any(repr(read(name)) in s for s in sources), f'Rebuild the notebook: {name} changed'


def test_kaggle_metadata_is_current():
    assert json.loads(read('kaggle/dataset/dataset-metadata.json')) == build(), 'Run kaggle_metadata.py'


def test_llms_files_match():
    assert read('llms.txt') == read('docs/llms.txt')


def test_documented_scores_match_results():
    test = json.loads(read('results/metrics.json'))['test']
    baselines = json.loads(read('results/baselines.json'))
    always_yes = baselines['classification']['reproducible']['always_positive']['f1']
    for page in ('README.md', 'docs/index.md', 'llms.txt', 'kaggle_metadata.py', 'kaggle/discussion.md',
                 'huggingface/model-card.md'):
        for value in [*test['f1'].values(), test['gpu_mae'], always_yes]:
            assert f'{value:.3f}' in read(page), f'{value:.3f} missing from {page}'
