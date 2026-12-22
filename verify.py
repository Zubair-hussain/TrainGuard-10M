"""Verify each full shard and the run boundaries before publication."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from generate import FEATURES, TARGETS

def verify(root):
    root=Path(root); manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['rows']==10_000_000
    rows=0; last_run=-1; partitions={}; positives={k:0 for k in TARGETS}
    for shard in manifest['shards']:
        path=root/shard['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==shard['sha256']
        table=pq.read_table(path); count=table.num_rows
        assert count==shard['rows']
        ids=table['run_id'].to_numpy().reshape(-1,100)
        assert ids[0,0]==last_run+1 and np.all(ids==ids[:,:1])
        assert np.all(np.diff(ids[:,0])==1)
        last_run=int(ids[-1,0])
        assert np.array_equal(table['step'].to_numpy().reshape(-1,100),np.broadcast_to(np.arange(100),ids.shape))
        for name in FEATURES+['next_gpu_utilization']:
            assert np.isfinite(table[name].to_numpy()).all()
        for name in TARGETS:
            a=table[name].to_numpy(); assert np.isin(a,[0,1]).all(); positives[name]+=int(a.sum())
        assert np.all(table['oom_next_10'].to_numpy()<=table['failure_next_10'].to_numpy())
        split=path.parent.name; partitions[split]=partitions.get(split,0)+count
        rows+=count
    assert rows==manifest['rows'] and last_run==99_999
    assert positives==manifest['positive_counts']
    assert partitions==dict(train=8_000_000,validation=1_000_000,test=1_000_000)
    print(json.dumps(dict(verified_rows=rows,split_rows=partitions,bytes=manifest['bytes'],positive_counts=positives),indent=2))

if __name__=='__main__': verify('data')
