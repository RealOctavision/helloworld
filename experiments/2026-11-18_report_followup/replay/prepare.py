from pathlib import Path
import sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;H=HERE.parent;sys.path.insert(0,str(H))
from decision_rules import load,frozen_scores,apply_update
d=load('selection');y=np.asarray(d['y']);e,f=frozen_scores(d);ep=e.argmax(1);fp=f.argmax(1)
cfg=json.loads((H/'update_frozen.json').read_text());gp=apply_update(d,cfg['selected'],cfg)
groups={'corrected':(ep!=y)&(fp==y)&(gp==fp),'protected':(ep==y)&(fp!=y)&(gp==ep),'harmful':(ep==y)&(fp!=y)&(gp==fp),'unchanged':(ep==y)&(fp==y)}
source=H.parent/'2026-11-15_weak8_colab/data/selection';ids=np.load(source/'id.npy');index=np.argsort(ids);parts=[];labels=[]
for name,mask in groups.items():
    candidates=np.flatnonzero(mask);assert len(candidates)>=4
    # First deterministic examples with different true services where possible.
    chosen=[];seen=set()
    for i in candidates:
        if int(y[i]) not in seen:chosen.append(int(i));seen.add(int(y[i]))
        if len(chosen)==4:break
    if len(chosen)<4:chosen.extend(int(i) for i in candidates if i not in chosen)
    parts.append(chosen[:4])
ix=np.asarray(parts).T.ravel();pos=np.searchsorted(ids[index],np.asarray(d['id'])[ix]);rows=index[pos]
assert np.array_equal(ids[rows],np.asarray(d['id'])[ix])
labels=np.tile(list(groups),4)
np.savez_compressed(HERE/'examples.npz',X=np.load(source/'X.npy',mmap_mode='r')[rows],s=np.load(source/'s.npy',mmap_mode='r')[rows],y=y[ix],id=ids[rows],expected_e=ep[ix],expected_f=fp[ix],expected_g=gp[ix],case=labels)
(HERE/'selection.json').write_text(json.dumps(dict(rows=len(ix),source='historical selection probe',selection='four examples per displayed outcome; chosen after seeing validation predictions; not representative prevalence',policy_sha256=hashlib.sha256((H/'update_frozen.json').read_bytes()).hexdigest(),source_ids=ids[rows].tolist()),indent=2)+'\n')
print('EXAMPLES_READY',len(ix),dict(zip(*np.unique(labels,return_counts=True))))
