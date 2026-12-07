"""Frozen baseline and common splits for the Ads/background experiments."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from contextlib import contextmanager
import fcntl, time
P=Path(__file__).resolve().parent
PREV=P.parent/'2026-11-19_app_classifier'
sys.path.insert(0,str(PREV))
from models import DATA,BUNDLE,setup,stats69,forward_neural
from classify import ApplicationClassifier
from rerank import shape_features
from rank_student import target_scores,hashes
from learn import measure
from full_eval import summarize
from threadpoolctl import threadpool_limits
LABELS=json.loads((BUNDLE/'manifest.json').read_text())['classes']
GROUP=np.array([LABELS.index(t) for t in ['google-ads','default-background','google-background']])
PAIRS=[(GROUP[0],GROUP[1]),(GROUP[2],GROUP[0]),(GROUP[1],GROUP[0])]
@contextmanager
def fit_slot():
    """Bound concurrent high-memory fits sharing this workstation's 24 GB."""
    folder=P/'cache'/'fit_slots';folder.mkdir(exist_ok=True)
    handle=None
    while handle is None:
        for k in range(3):
            fd=(folder/str(k)).open('a')
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:fd.close();continue
            handle=fd;break
        if handle is None:time.sleep(3)
    try:yield
    finally:handle.close()
def local_evaluation():
    import importlib.util
    spec=importlib.util.spec_from_file_location('ads_drift_evaluation',P/'evaluate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def read(folder,name):return np.load(folder/(name+'.npy'),mmap_mode='r')
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
def indices(part):
    folder=P/'cache'/part
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'ix.npy'
    if path.exists():return np.load(path)
    if part=='test':ids=np.arange(len(read(DATA/'test','y')))
    elif part=='valid':ids=np.load(PREV/'cache/valid/ix.npy')
    else:
        xx=read(DATA/'selection','X');rng=np.random.default_rng(190637)
        used=hashes(xx,np.load(PREV/'cache/adapt/ix.npy'))
        if part=='trainplus':used=np.concatenate([used,hashes(xx,indices('train'))])
        idx=np.arange(len(xx));keys=hashes(xx,idx)
        pool=idx[(keys%5<3)&~np.isin(keys,used)]
        ids=pool if part=='trainplus' else np.sort(rng.choice(pool,min(1300000,len(pool)),replace=False))
    np.save(path,ids);return ids
def folder(part):
    if part.startswith('week') or part in ('blind','mined'):return P/'cache'/part
    return DATA/('selection' if part!='test' else 'test')
def batches(part,size=2048):
    d=folder(part);idx=indices(part)
    mats=[read(d,k) for k in ('X','s','extra','y')]
    for lo in range(0,len(idx),size):
        ix=idx[lo:lo+size];yield lo,ix,*(a[ix] for a in mats)
def save_block(stores,path,k,lo,v,total):
    if k not in stores:stores[k]=np.lib.format.open_memmap(path/(k+'.npy'),mode='w+',dtype=v.dtype,shape=(total,*v.shape[1:]))
    stores[k][lo:lo+len(v)]=v
@torch.inference_mode()
def prepare(part,model):
    d=P/'cache'/part;ids=indices(part);n=len(ids)
    if (d/'ready.json').exists():return
    teacher=model.team;store={};v=read(DATA/'v2',('test' if part=='test' else 'selection')+'_logits')
    for lo,idx,x,s,e,y in batches(part,4096):
        x=x.astype('f4');lens=(x[:,1]!=0).sum(1)
        b=teacher.bias[np.searchsorted(teacher.bounds,lens)].astype('f4')
        neural=np.concatenate([forward_neural(teacher.cnn,torch.from_numpy(x[j:j+512]),s[j:j+512]).numpy() for j in range(0,len(x),512)])
        tree=teacher.tree.inplace_predict(stats69(s,'with_ipt'),predict_type='margin')
        z=(.75*neural+.25*tree+b).astype('f4')
        vv=v[idx]+model.bias[np.searchsorted(model.bounds,lens)]
        mixed,pred=target_scores(z,vv,neural+b,shape_features(x,s,e),model)
        for k,a in [('score',pred.astype('f4')),('z',z),('y',y),('v',vv.astype('f4'))]:
            save_block(store,d,k,lo,a,n)
        if lo%262144==0:print(part,lo,n,flush=True)
    for a in store.values():a.flush()
    if part=='test':
        old=read(PREV/'full','rerank_accuracy');bad=0
        for j in range(0,n,8192):bad+=int((old[j:j+8192]!=store['score'][j:j+8192].argmax(1)).sum())
        assert bad<=3,bad
    else:bad=None
    dump(d/'ready.json',dict(rows=n,baseline_mismatches=bad))
if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        m=ApplicationClassifier()
        for part in sys.argv[1:]:prepare(part,m)
