"""Kaggle streaming training; validation selects checkpoint; test evaluated once."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file, load_file
from model import TrainGuard
from generate import FEATURES, TARGETS

def batches(root, split, mean, std, shuffle=False, batch_size=512):
    paths = sorted((Path(root)/'data'/split).glob('*.parquet'))
    if not paths:
        raise ValueError(f'Missing partition: {split}')
    if shuffle:
        random.shuffle(paths)
    for path in paths:
        table = pq.read_table(path)
        x = np.stack([table[k].to_numpy() for k in FEATURES], axis=-1).reshape(-1, 100, 8)
        y = np.stack([table[k].to_numpy() for k in TARGETS+['next_gpu_utilization']], axis=-1).reshape(-1, 100, 5)
        # Six disjoint 16-step windows per run; no window crosses a run boundary.
        x = ((x[:, :96]-mean)/std).reshape(-1, 16, 8).astype('float32')
        y = y[:, :96].reshape(-1, 16, 5)[:, -1].astype('float32')
        order = np.random.permutation(len(x)) if shuffle else np.arange(len(x))
        for i in range(0, len(x), batch_size):
            idx = order[i:i+batch_size]
            yield torch.from_numpy(x[idx]), torch.from_numpy(y[idx])

def evaluate(model, root, split, mean, std, device):
    model.eval()
    tp=np.zeros(4); fp=tp.copy(); fn=tp.copy(); correct=tp.copy()
    error=0.; count=0; total_loss=0.
    with torch.no_grad():
        for x,y in batches(root, split, mean, std):
            x,y=x.to(device), y.to(device)
            z=model(x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z[:,:4], y[:,:4])+torch.nn.functional.mse_loss(z[:,4], y[:,4])
            total_loss+=loss.item()*len(x)
            pred=(z[:,:4].sigmoid()>=.5).cpu().numpy(); truth=y[:,:4].cpu().numpy().astype(bool)
            tp+=(pred & truth).sum(0); fp+=(pred & ~truth).sum(0); fn+=(~pred & truth).sum(0)
            correct+=(pred==truth).sum(0)
            error+=float((z[:,4]-y[:,4]).abs().sum()); count+=len(x)
    return dict(loss=total_loss/count, windows=count, gpu_mae=error/count,
        f1=dict(zip(TARGETS,(2*tp/np.maximum(2*tp+fp+fn,1)).tolist())),
        accuracy=dict(zip(TARGETS,(correct/count).tolist())))

def train(root, out, epochs=10, repo=None):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    # Fit normalization exclusively on training rows using bounded memory.
    sums=np.zeros(8); squares=np.zeros(8); n=0
    for path in sorted((Path(root)/'data'/'train').glob('*.parquet')):
        table=pq.read_table(path, columns=FEATURES)
        x=np.stack([table[k].to_numpy() for k in FEATURES], axis=1).astype('float64')
        sums+=x.sum(0); squares+=(x*x).sum(0); n+=len(x)
    if not n: raise ValueError('No training data')
    mean=sums/n; std=np.sqrt(np.maximum(squares/n-mean**2,1e-8))
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    model=TrainGuard().to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    best=float('inf'); history=[]
    for epoch in range(epochs):
        model.train()
        for x,y in batches(root,'train',mean,std,shuffle=True):
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True); z=model(x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z[:,:4],y[:,:4])+torch.nn.functional.mse_loss(z[:,4],y[:,4])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
        result=evaluate(model,root,'validation',mean,std,device)
        history.append(result); print(epoch+1,result,flush=True)
        if result['loss']<best:
            best=result['loss']
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(out/'model.safetensors'))
    model.load_state_dict(load_file(str(out/'model.safetensors'),device=device))
    metrics=evaluate(model,root,'test',mean,std,device)
    config=dict(features=FEATURES, targets=TARGETS+['next_gpu_utilization'],window=16,
        mean=mean.tolist(),std=std.tolist(),parameters=sum(p.numel() for p in model.parameters()),architecture='Conv1d + 2-layer GRU',seed=42)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'metrics.json').write_text(json.dumps(dict(test=metrics,validation_history=history),indent=2))
    import shutil
    shutil.copy('model.py',out/'model.py')
    if Path('LICENSE').exists(): shutil.copy('LICENSE',out/'LICENSE')
    (out/'README.md').write_text('---\nlicense: apache-2.0\nlibrary_name: pytorch\ntags:\n- synthetic\n- training-telemetry\n---\n# TrainGuard-v1\n\nConv1d + GRU trained on TrainGuard-10M synthetic telemetry.\nSimulation results do not establish performance on real training runs.\n\nLoad model.py TrainGuard with safetensors.torch.load_file; normalize feature\nwindows using config.json mean/std. Input shape [batch,16,8]. First four outputs\nare classification logits; fifth is next-step GPU utilization.\n\nMeasured held-out test results:\n```json\n'+json.dumps(metrics,indent=2)+'\n```\n',encoding='utf-8')
    if repo:
        from huggingface_hub import HfApi
        api=HfApi(); api.create_repo(repo,exist_ok=True)
        api.upload_folder(repo_id=repo,folder_path=str(out))
    return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='model')
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--repo')
    a=p.parse_args()
    if a.epochs<1: p.error('epochs must be positive')
    train(a.data,a.out,a.epochs,a.repo)
