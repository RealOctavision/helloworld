"""Replay saved sampling RNG without training; verify actual sampled coverage."""
from pathlib import Path
import json,hashlib
import numpy as np
H=Path(__file__).resolve().parent
results=json.loads((H/'sample_coverage.json').read_text()) if (H/'sample_coverage.json').exists() else {}
for folder in sorted((H/'runs').iterdir()):
    if not folder.name.startswith(('expanded_control_','expanded_data_','expanded_uniform_','continued_')) or folder.name in results:continue
    if not (folder/'complete.json').exists():continue
    p=json.loads((folder/'protocol.json').read_text());done=json.loads((folder/'complete.json').read_text());pool=p['pool'];d=H/'data'/pool
    ix=np.load(d/('cap100000.npy' if pool=='train' else 'all.npy'));y=np.load(d/'y.npy',mmap_mode='r')[ix];buckets=[np.flatnonzero(y==c) for c in range(53)];q=np.array(p['sample_prior']);rng=np.random.default_rng(p['seed']);seen=np.zeros(len(ix),bool);draws=np.zeros(53,'i8');order=hashlib.sha256();label_order=hashlib.sha256()
    for step in range(p['steps']):
        labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(p['batch'])),52);label_order.update(labels.tobytes());u=rng.random(p['batch']);rows=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)])
        order.update(ix[rows].tobytes());seen[rows]=True;draws+=np.bincount(labels,minlength=53)
    assert order.hexdigest()==done['batch_order_sha256'],folder.name
    if 'label_order_sha256' in done:assert label_order.hexdigest()==done['label_order_sha256']
    old_n=len(np.load(H/'data/train/y.npy',mmap_mode='r'));added=seen&(ix>=old_n) if pool=='train_augmented' else np.zeros(len(seen),bool)
    r=dict(eligible_rows=len(ix),draws=int(draws.sum()),unique_rows_seen=int(seen.sum()),unique_added_source_rows_seen=int(added.sum()),eligible_per_class=np.bincount(y,minlength=53).tolist(),draws_per_class=draws.tolist(),unique_seen_per_class=np.bincount(y[seen],minlength=53).tolist(),unique_added_per_class=np.bincount(y[added],minlength=53).tolist(),batch_replay_hash_verified=True,note='Coverage of this additional training stage only; starting checkpoint had prior training exposure')
    results[folder.name]=r;print('SAMPLE_COVERAGE',folder.name,r['draws'],r['unique_rows_seen'],r['unique_added_source_rows_seen'],flush=True)
(H/'sample_coverage.json').write_text(json.dumps(results,indent=2)+'\n')
