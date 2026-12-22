"""Wait for Kaggle completion, then collect and publish actual trained weights."""
import argparse
import time
import requests
import json
from pathlib import Path
from datetime import datetime, timezone
from collect_model import collect

def network_retry(fn):
    for attempt in range(5):
        try:
            return fn()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt==4: raise
            print('Transient network error; retrying',flush=True)
            time.sleep(10)

def watch(username, timeout_hours=8):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();network_retry(api.authenticate)
    deadline=time.monotonic()+timeout_hours*3600
    while time.monotonic()<deadline:
        result=network_retry(lambda: api.kernels_status(username+'/trainguard-10m-training-and-hugging-face-export'))
        value=getattr(result,'status',None)
        if value is None and isinstance(result,dict): value=result.get('status')
        status=str(value).lower()
        print('Kaggle:',status,flush=True)
        Path('pipeline-status.json').write_text(json.dumps(dict(status=status,updated=datetime.now(timezone.utc).isoformat(),notebook='https://www.kaggle.com/code/'+username+'/trainguard-10m-training-and-hugging-face-export'),indent=2))
        if 'complete' in status:
            network_retry(lambda: collect(username))
            Path('pipeline-status.json').write_text(json.dumps(dict(status='model_published',updated=datetime.now(timezone.utc).isoformat(),model='https://huggingface.co/zubairH123/TrainGuard-v1'),indent=2))
            return
        if any(x in status for x in ['error','cancel','fail']):
            raise RuntimeError('Kaggle training did not complete successfully: '+status+' '+str(getattr(result,'failure_message','')))
        time.sleep(30)
    raise TimeoutError('Kaggle training exceeded the monitoring deadline')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--username',required=True);a=p.parse_args();watch(a.username)
