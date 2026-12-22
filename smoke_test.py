"""Exercise real data loading, optimizer, evaluation and SafeTensors reload."""
import json
import tempfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from model import TrainGuard
from train import train, batches

torch.set_num_threads(2)
with tempfile.TemporaryDirectory(dir='.') as tmp:
    root=Path(tmp)
    for split in ['train','validation','test']:
        source=next((Path('data')/'data'/split).glob('*.parquet'))
        target=root/'data'/split/'sample.parquet'; target.parent.mkdir(parents=True)
        pq.write_table(pq.read_table(source).slice(0,200),target)
    metrics=train(root,root/'model',epochs=1)
    config=json.loads((root/'model'/'config.json').read_text())
    model=TrainGuard().eval()
    model.load_state_dict(load_file(str(root/'model'/'model.safetensors')))
    x,y=next(batches(root,'test',np.array(config['mean']),np.array(config['std'])))
    with torch.no_grad(): z=model(x)
    assert z.shape==(12,5) and torch.isfinite(z).all()
    assert metrics['windows']==12 and np.isfinite(metrics['loss'])
    assert 1_000_000<=config['parameters']<=5_000_000
    print('PASS: training, evaluation, export and reload;',config['parameters'],'parameters')
    Path('smoke-test-result.json').write_text(json.dumps(dict(passed=True,parameters=config['parameters'],test_windows=12,note='Pipeline smoke test only; not a full training benchmark.'),indent=2))
