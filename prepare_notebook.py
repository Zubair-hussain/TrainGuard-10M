"""Build a portable Kaggle notebook embedding the project source (no credentials)."""
import json
from pathlib import Path

def build(username=None):
    folder=Path('kaggle'); folder.mkdir(exist_ok=True)
    cells=[]
    def cell(source, kind='code'):
        item=dict(id='cell-'+str(len(cells)),cell_type=kind,metadata={},source=source)
        if kind=='code': item.update(execution_count=None,outputs=[])
        cells.append(item)
    cell('# TrainGuard-10M → TrainGuard-v1\n\nTrain on 10 million synthetic telemetry rows, evaluate held-out runs, export SafeTensors, then publish to Hugging Face.\n\nEnable Internet and a GPU. Optional: add and enable a Kaggle Secret named `HF_TOKEN` with write access for direct upload. Without that secret, run collect_model.py locally after completion to publish exported weights. Publishing occurs only after successful training and evaluation. Default: 10 epochs. Data are simulated; scores do not establish real-world reliability.', 'markdown')
    cell('%pip install -q pyarrow safetensors huggingface_hub')
    for file in ['generate.py','model.py','train.py']:
        cell('from pathlib import Path\nPath('+repr(file)+').write_text('+repr(Path(file).read_text(encoding='utf-8'))+', encoding="utf-8")')
    cell('from pathlib import Path\nPath("LICENSE").write_text('+repr(Path('LICENSE').read_text(encoding='utf-8'))+', encoding="utf-8")')
    cell('import os\nfrom kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import HfApi, snapshot_download\nrepo = None\ntry:\n    token = UserSecretsClient().get_secret("HF_TOKEN")\nexcept Exception:\n    print("HF_TOKEN Secret unavailable; export locally for the publishing script.")\nelse:\n    os.environ["HF_TOKEN"] = token\n    repo = HfApi().whoami()["name"] + "/TrainGuard-v1"\ndata_root = snapshot_download(repo_id="zubairH123/TrainGuard-10M", repo_type="dataset", local_dir="/kaggle/temp/trainguard-data", token=False)')
    cell('from train import train\nmetrics = train(data_root, "/kaggle/working/TrainGuard-v1", epochs=10, repo=repo)\nprint(metrics)')
    notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.10')),nbformat=4,nbformat_minor=5)
    (folder/'trainguard.ipynb').write_text(json.dumps(notebook,indent=2),encoding='utf-8')
    metadata=dict(id=(username or 'YOUR_KAGGLE_USERNAME')+'/trainguard-10m-training-and-hugging-face-export',title='TrainGuard 10M Training and Hugging Face Export',code_file='trainguard.ipynb',language='python',kernel_type='notebook',is_private=False,enable_gpu=True,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[])
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--username'); a=p.parse_args();build(a.username)
