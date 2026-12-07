"""Entrypoints, aligned features, and canonical provenance for the 53-way guard."""
from pathlib import Path
import csv,hashlib,json,os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[v]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
ALL=HERE.parents[1]/"all53";ROOT=ALL.parents[2]
sys.path.insert(0,str(ALL))
import paired as p
from readout import StudentFamily
from decisions import decision
from confirm_readout import samples
from scipy.spatial import cKDTree
BENCH=p.core.HERE;EXP=p.original.OLD/"data_m/expanded"
H=15;RIVALS=(1,51,14);SEEDS=(501,502);MODELS=("teacher_fusion","student447_archived")
POPS=("xs_202504","xs_202505","fresh_s_may")
assert [p.core.CLASSES[i] for i in (H,*RIVALS)]==["google-hangouts","google-www","google-background","youtube"]
sha=p.core.sha
def dump(path,d):p.core.dump(path,d)
def table(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(path,**z):
    temp=Path(path).with_suffix(".tmp")
    with temp.open("wb") as f:np.savez_compressed(f,**z)
    temp.replace(path)
def load(path):
    with np.load(path) as f:return {k:f[k] for k in f.files}
def canon(x):
    x=np.array(x,dtype="<i4",order="C",copy=True)
    active=x[:,1]!=0;x[:,0]=np.clip(x[:,0],0,65000);x[:,2]=np.clip(x[:,2],1,1500);x*=active[:,None]
    return x
def hashes(x):
    keys=np.empty(len(x),dtype="V16")
    for lo in range(0,len(x),4096):
        a=canon(x[lo:lo+4096]);keys[lo:lo+len(a)]=np.array([hashlib.blake2b(v,digest_size=16).digest() for v in a],dtype="V16")
    return keys
def unique(a):
    _,r,n=np.unique(a,return_counts=True,return_inverse=True);return n[r]==1
def group(y):
    out=np.full(len(y),4,dtype="i4")
    for j,k in enumerate((H,*RIVALS)):out[y==k]=j
    return out
def outside(q,model,strict):
    prior=p.core.read(ALL/"decision/selection.json")
    if strict:
        choice=prior["selection"][model]["strict"];assert choice["preserve"]
        z=np.log(q.astype("f8").clip(1e-30))+choice["t"]*np.asarray(prior["prior"])
    else:z=q.copy()
    z[:,H]=-np.inf
    return z.argmax(1)
def basics(q):
    z=np.log(q.astype("f4").clip(1e-30));h=z[:,H].copy();z[:,H]=-np.inf
    r=z.argmax(1);m=h-z[np.arange(len(r)),r]
    return q.argmax(1),r,m
def bases(x,seed):
    qt=p.fusion.make_predictor(seed)({"X":x})
    f=StudentFamily("student447",seed)
    try:qs=f.predict(x,["archived"])["archived"]
    finally:f.close()
    return {MODELS[0]:qt,MODELS[1]:qs}
