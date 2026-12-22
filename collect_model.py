"""Once Kaggle finishes, download exports and publish using the local HF login."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi

def collect(username):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    kernel=username+'/trainguard-10m-training-and-hugging-face-export'
    status=api.kernels_status(kernel)
    print(status)
    api.kernels_output(kernel,path='kaggle-output',quiet=False)
    paths=list(Path('kaggle-output').rglob('model.safetensors'))
    if len(paths)!=1: raise RuntimeError('No unique trained export found; notebook may still be running')
    folder=paths[0].parent
    for file in ['config.json','metrics.json','model.py','README.md']:
        if not (folder/file).is_file(): raise RuntimeError('Incomplete export: '+file)
    metrics=json.loads((folder/'metrics.json').read_text())
    if metrics['test']['windows']!=60_000: raise RuntimeError('Unexpected test window count')
    hf=HfApi();repo=hf.whoami()['name']+'/TrainGuard-v1'
    hf.create_repo(repo,exist_ok=True);hf.upload_folder(repo_id=repo,folder_path=str(folder))
    print('https://huggingface.co/'+repo)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--username',required=True);a=p.parse_args();collect(a.username)
