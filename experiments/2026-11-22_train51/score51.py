"""Calibrate the merged-label joint model and write its scores for the 51-class experts."""
import argparse
import gc
import json
import os
from pathlib import Path
import numpy as np
import torch
import xgboost as xgb

from train51 import ROOT,SOURCE,RECIPE,MAP,TARGET,core,dump,read,make_model,population,features
import fit_bias
core.C=fit_bias.C=51
ORIG=ROOT.parent/'2026-11-19_ads_drift/cache'
PARTS=('calibration','selection','spare','blind','test')
BOUNDS=(8,16,29)

def folder(part):
    return ORIG/part if part in ('blind','spare') else SOURCE/part

def write_map(path,shape,dtype,fill):
    if path.exists():
        arr=np.load(path,mmap_mode='r')
        assert arr.shape==shape and arr.dtype==np.dtype(dtype),path
        return arr
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial.npy')
    arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=dtype,shape=shape)
    fill(arr)
    arr.flush()
    tmp.replace(path)
    return arr

def tree_cache():
    net=xgb.Booster()
    net.load_model(ROOT/'tree.ubj')
    use_cuda=os.environ.get('MERGED51_TREE_DEVICE')=='cuda'
    if use_cuda:
        import cupy as cp
    net.set_param({'device':'cuda' if use_cuda else 'cpu','nthread':4})
    for part in PARTS:
        s=read(folder(part),'s')
        def fill(out):
            for lo in range(0,len(s),24000):
                sl=slice(lo,lo+24000)
                f=features(None,s[sl],'with_ipt','stats')
                if use_cuda:
                    out[sl]=cp.asnumpy(net.inplace_predict(cp.asarray(f),predict_type='margin'))
                else:
                    out[sl]=net.inplace_predict(f,predict_type='margin')
        write_map(ROOT/'tree_cache'/(part+'.npy'),(len(s),51),'f4',fill)
        print('Tree scores',part,flush=True)

def raw_scores(seed,device):
    out=ROOT/str(seed)
    core.setup(4)
    model=make_model(seed,True)
    model.load_state_dict(torch.load(out/'joint.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    for part in PARTS:
        data=folder(part);x=read(data,'X');s=read(data,'s')
        tree=read(ROOT/'tree_cache',part)
        def fill(a):
            with torch.inference_mode():
                for lo in range(0,len(x),4096):
                    sl=slice(lo,lo+4096)
                    f=features(None,s[sl],'with_ipt','stats')
                    z=model(torch.as_tensor(np.array(x[sl],dtype='f4'),device=device),torch.as_tensor(f,device=device))
                    a[sl]=.75*z.cpu().numpy()+.25*tree[sl]
        write_map(out/'raw'/(part+'.npy'),(len(x),51),'f4',fill)
        print('Whole-flow scores',seed,part,flush=True)

def lengths(part):
    x=read(folder(part),'X')
    def fill(a):
        for lo in range(0,len(x),65536):
            sl=slice(lo,lo+65536)
            a[sl]=np.searchsorted(BOUNDS,(x[sl,1]!=0).sum(1))
    return write_map(ROOT/'lengths'/(part+'.npy'),(len(x),),'u1',fill)

def probe(ids):
    z=ids.astype('u8')+np.uint64(202611150053)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return (z^(z>>np.uint64(31))).astype('f8')/2**64<.25

def choose_bias(base,other,z,y,group=None):
    values=[]
    for ratio in (0.,.5,1.):
        bias=base+ratio*(other-base)
        cm=np.zeros((51,51),dtype='i8')
        for lo in range(0,len(y),40000):
            sl=slice(lo,lo+40000)
            correction=bias if group is None else bias[group[sl]]
            p=(z[sl]+correction).argmax(1)
            cm+=np.bincount(51*y[sl]+p,minlength=51**2).reshape(51,51)
        f1=(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()
        values.append((float(f1),ratio,bias))
    return max(values,key=lambda v:(v[0],-v[1]))

def calibrate(seed):
    out=ROOT/str(seed)
    if (out/'frozen.json').exists():return
    cz=read(out/'raw','calibration');vz=read(out/'raw','selection')
    cy=MAP[read(folder('calibration'),'y')];vy=MAP[read(folder('selection'),'y')]
    ci,vi=[read(folder(part),'probe') if (folder(part)/'probe.npy').exists() else probe(read(folder(part),'id')) for part in ('calibration','selection')]
    prior=population();q=np.sqrt(prior);q/=q.sum()
    effective=np.exp(.75*np.log(q)-.25*np.log(51));effective/=effective.sum()
    start=np.array(core.calibration(cz[ci],cy[ci],prior,effective)['bias'],dtype='f4')
    b,_=fit_bias.fit(cz[ci],cy[ci],start)
    _,shrink,initial=choose_bias(start,b,vz[vi],vy[vi])
    b,_=fit_bias.fit(cz,cy,initial)
    cg,vg=lengths('calibration'),lengths('selection')
    bb=np.tile(b,(4,1));cp=(cz+b).argmax(1)
    for g in range(4):
        keep=cg==g
        fixed=np.bincount(cy[~keep]*51+cp[~keep],minlength=51**2).reshape(51,51)
        bb[g],_=fit_bias.fit(cz[keep],cy[keep],b,fixed_cm=fixed)
        cp[keep]=(cz[keep]+bb[g]).argmax(1)
    score,strength,bias=choose_bias(b[None,:],bb,vz,vy,vg)
    dump(out/'frozen.json',dict(bias=bias.tolist(),shrink=shrink,length_strength=strength,validation=score))
    print('Calibrated',seed,score,flush=True)

def cache(seed):
    out=ROOT/str(seed)
    bias=np.array(json.loads((out/'frozen.json').read_text())['bias'])
    for part in ('train','trainplus','valid','spare','blind','test'):
        split=part if part in ('spare','blind','test') else 'selection'
        own=part in ('blind','spare')
        ix=np.arange(len(read(ORIG/part,'y'))) if own else read(ORIG/part,'ix')
        z=read(out/'raw',split); g=lengths(split)
        yy=MAP[read(ORIG/part,'y')]
        assert np.array_equal(yy,MAP[read(folder(split),'y')[ix]])
        dst=out/'cache'/part
        dst.mkdir(parents=True,exist_ok=True)
        np.save(dst/'y.npy',yy.astype('i2'))
        if not own:np.save(dst/'ix.npy',ix)
        def fill(a):
            for lo in range(0,len(ix),24000):
                sl=slice(lo,lo+24000);ids=ix[sl]
                a[sl]=z[ids]+bias[g[ids]]
        write_map(dst/'z.npy',(len(yy),51),'f4',fill)
        print('Calibrated split',seed,part,flush=True)
    meta=json.loads((ORIG/'spare/cohort_ready.json').read_text())
    agg=lambda n:np.bincount(MAP,weights=np.asarray(n),minlength=51).astype('i8').tolist()
    dump(out/'cache/spare/cohort_ready.json',{k:agg(meta[k]) for k in ('all_eligible','support')})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('tree','seed'))
    p.add_argument('--seed',type=int,default=815)
    p.add_argument('--device',default='mps')
    a=p.parse_args()
    if a.stage=='tree':tree_cache()
    else:
        raw_scores(a.seed,a.device)
        calibrate(a.seed)
        cache(a.seed)
