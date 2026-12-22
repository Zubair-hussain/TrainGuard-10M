"""Explicit publishing CLI. Never embeds account credentials in artifacts."""
import argparse
import json
import shutil
from pathlib import Path

def hf_dataset():
    from huggingface_hub import HfApi
    from verify import verify
    verify('data')
    api=HfApi(); account=api.whoami()['name']; repo=account+'/TrainGuard-10M'
    for name in ['generate.py','model.py','train.py','requirements.txt']:
        shutil.copy(name,Path('data')/name)
    api.create_repo(repo,repo_type='dataset',exist_ok=True)
    api.upload_folder(repo_id=repo,repo_type='dataset',folder_path='data',ignore_patterns=['.cache/**'])
    print('https://huggingface.co/datasets/'+repo)

def kaggle_dataset(username):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from verify import verify
    verify('data')
    metadata=dict(title='TrainGuard-10M Synthetic Training Telemetry',id=username+'/trainguard-10m',licenses=[dict(name='apache-2.0')],
        subtitle='10 million simulated telemetry rows for training reliability research',
        description=Path('data/README.md').read_text(encoding='utf-8').split('---',2)[-1].strip())
    Path('data/dataset-metadata.json').write_text(json.dumps(metadata,indent=2))
    api=KaggleApi(); api.authenticate()
    result=api.dataset_create_new('data',public=True,dir_mode='zip',convert_to_csv=False)
    print('Kaggle create response:',result,flush=True)
    if getattr(result,'error',None) or str(getattr(result,'status','')).lower()!='ok':
        raise RuntimeError('Kaggle dataset creation failed: '+str(result))
    print('https://www.kaggle.com/datasets/'+username+'/trainguard-10m')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('target',choices=['hf-dataset','kaggle-dataset','kaggle-train']);p.add_argument('--username')
    a=p.parse_args()
    if a.target=='hf-dataset': hf_dataset()
    elif not a.username: p.error('--username required for Kaggle')
    elif a.target=='kaggle-dataset': kaggle_dataset(a.username)
    else:
        from prepare_notebook import build
        from kaggle.api.kaggle_api_extended import KaggleApi
        build(a.username); api=KaggleApi();api.authenticate();result=api.kernels_push('kaggle')
        if getattr(result,'error',None): raise RuntimeError(str(result))
        print(result)
