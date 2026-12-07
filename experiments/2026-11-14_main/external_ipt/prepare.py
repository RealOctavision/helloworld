"""Freeze source-capture split and matched paired-training protocol before fitting."""
import collections, hashlib, json, shutil, tarfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    with np.load(HERE/'data/all.npz') as z:d=dict(z)
    classes=['Google Play Store','Instagram','Youtube'];y=np.array([classes.index(a) for a in d['app']])
    assert len(set(d['id']))==len(y)
    assert np.isfinite(d['X']).all() and d['X'][:,2].max()<=1500
    source=d['scenario']=='A';validation=np.zeros(len(y),dtype=bool)
    # Last nonempty capture per app, determined by file name, without scores.
    val_captures={}
    for c,app in enumerate(classes):
        caps=sorted(set(d['capture'][source&(y==c)]));assert len(caps)>=3,(app,caps)
        val_captures[app]=caps[-1];validation |= source&(d['capture']==caps[-1])
    train=source&~validation
    counts=np.bincount(y[train],minlength=3);n=min(200,int(counts.min()));assert n>=20,counts
    bundle=HERE/'bundle';bundle.mkdir(exist_ok=True)
    def save(path,ii):
        np.savez_compressed(path,X=d['X'][ii],y=y[ii],**{k:d[k][ii] for k in ['id','capture','scenario','version']})
    save(bundle/'validation.npz',validation)
    for seed in (701,702):
        rng=np.random.default_rng(seed);idx=np.concatenate([rng.choice(np.flatnonzero(train&(y==c)),n,replace=False) for c in range(3)])
        save(bundle/f'train_s{seed}.npz',idx)
        assert not set(d['capture'][idx])&set(d['capture'][validation])
    for s in 'BE':
        idx=d['scenario']==s
        assert all(np.bincount(y[idx],minlength=3)>0)
        save(HERE/'data'/f'test_{s}.npz',idx)
    shutil.copy2(HERE.parent/'mixed_month_cnn/bundle/public_checkpoint.pth',bundle/'public_checkpoint.pth')
    shutil.copy2(HERE.parent/'mixed_month_cnn/sources/cnn_comparison.py',HERE/'cnn_comparison.py')
    p=dict(date='2026-11-15',dataset='ITC-Net-Blend-60',study='external feature-utility replication, not zero-shot CESNET service transfer',
        classes=classes,seeds=[701,702],arms=['no_ipt','with_ipt'],train_scenario='A',
        validation_captures=val_captures,test_scenarios=['B','E'],train_per_class=n,
        train_available=counts.tolist(),validation_counts=np.bincount(y[validation],minlength=3).tolist(),
        test_counts={s:np.bincount(y[d['scenario']==s],minlength=3).tolist() for s in 'BE'},
        input='First up-to-30 UDP datagrams, payload size bytes, direction +/-1, adjacent IPT milliseconds; minimum 10 packets; zero padding',
        connection='One capture/UDP 5-tuple; observed client Initial >=1200 bytes and matching server Initial; no time windows; exclude changing client CID or mixed versions',
        accepted_versions=['00000001','faceb002'],labels='Originating Android app, not domain/service label',
        forbidden_inputs=['IP address','port','domain','payload content','QUIC version','absolute timestamp','capture/environment identity'],
        backbone='Same CESNET 30pktTCNET_256 public checkpoint, 448-to-3 fresh head; same pretrained BN frozen, stable GeM',
        batch_size=64,updates=2000,warmup_updates=200,validation_interval=40,lr=1e-4,weight_decay=1e-4,
        sampling='Identical seeded uniform row sampling with replacement per update; balanced source subset',
        selection='Source A held-out capture macro-F1, then lower CE, then earlier update; never B/E scores',
        primary='Per-environment and pooled B+E macro-F1, two-seed mean; accuracy and per-app precision/recall/F1',
        secondary='Common SIZE/DIR-unseen subset excluding union of both training seeds and validation',
        uncertainty='Paired app-stratified capture-cluster bootstrap, conditional on these environments; not population-wide geographic confidence',
        decision='External support only if >=1pp F1 improvement consistently across environments and seeds, and paired pooled capture-bootstrap interval excludes zero; reverse for exclusion; otherwise retain paired tracks and provisional CESNET performance baseline',
        limitations=['Three apps, small capture count; not 20-service validation','App/device/ISP/location/version changes are confounded','QUIC v1/mvfst protocol composition differs across environments','Selected source validation is not an unbiased source test'],
        artifacts={f.name:sha(f) for f in bundle.iterdir()},
        test_hashes={s:sha(HERE/'data'/f'test_{s}.npz') for s in 'BE'},
        code_hashes={f:sha(HERE/f) for f in ['extract_itc.py','prepare.py','run.py','cnn_comparison.py']})
    dump(HERE/'protocol.json',p)
    with tarfile.open(HERE/'training_bundle.tar.gz','w:gz') as tar:
        for f in ['protocol.json','run.py','cnn_comparison.py']:tar.add(HERE/f,arcname=f)
        tar.add(bundle,arcname='bundle')
    print(json.dumps(p,indent=2,ensure_ascii=False))
