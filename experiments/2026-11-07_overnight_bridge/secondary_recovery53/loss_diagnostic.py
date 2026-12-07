"""Post-hoc readout of loss on fixed train-bank subsets; no model changes or selection."""
import csv
from model import *
import importlib.util
local_spec=importlib.util.spec_from_file_location("recovery53_fit",HERE / "fit.py")
local_fit=importlib.util.module_from_spec(local_spec)
local_spec.loader.exec_module(local_fit)
batches=local_fit.batches
from torch.nn import functional as F

p.core.setup(1)
x,y,hi,march=p.original.dataset()
rows=[]
for seed in (501,502):
    ids=batches(seed,len(hi),march['y'])
    spec=p.core.read(HERE/f'seed_{seed}.json')
    assert p.digest_array(ids)==spec['draws']
    used=np.zeros(len(y),dtype=bool);used[ids.ravel()]=True
    rng=np.random.default_rng(2026110709+seed)
    with np.load(p.HERE/f'targets_{seed}.npz') as z:q=torch.from_numpy(z['fusion'])
    for recent in (False,True):
        for visited in (False,True):
            loc=np.flatnonzero((np.arange(len(y))>=len(hi))==recent)
            loc=loc[used[loc]==visited]
            ix=rng.choice(loc,size=min(len(loc),2048),replace=False)
            for arm in ARMS:
                net=load_variant(seed,arm)
                with torch.no_grad():
                    z=torch.cat([net(torch.as_tensor(x[j],dtype=torch.float32)) for j in np.array_split(ix,16)])
                ce=F.cross_entropy(z,y[ix],label_smoothing=.015).item()
                kl=F.kl_div((z/2).log_softmax(1),q[ix],reduction='batchmean').item()
                rows.append(dict(seed=seed,source='march' if recent else 'historical',drawn_in_800=visited,
                   n=len(ix),ids_sha=p.digest_array(ix),arm=arm,ce=ce,kl_T2=kl,mixed=.65*ce+.35*4*kl,
                   accuracy=float((z.argmax(1)==y[ix]).float().mean()),argmax_agreement=float((z.argmax(1)==q[ix].argmax(1)).float().mean())))
with (HERE/'loss_diagnostic.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
