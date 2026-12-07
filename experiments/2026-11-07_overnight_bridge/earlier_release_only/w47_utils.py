import csv,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
D=HERE.parent;ROOT=D.parents[1]
VINTAGE=ROOT/'experiments/2026-10-01_autoloop/current_runtime_results/cross_period_quic22'
ARCHIVE=ROOT/'experiments/2026-10-01_autoloop/quic22_week47_complete.tar.gz'
SIDE=ROOT/'side_experiments'
OLD=SIDE/'2026-11-06_overnight53';SP=SIDE/'2026-11-06_specificity53'
MIX=D/'student_support/portable';SOURCE=VINTAGE/'cohort_raw.npz'
PROTOCOL='b9b2bc2f3e1f8d8ecb783efd0967bba85cad92080fa190628413940db8c355ac'

def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    q=p.with_suffix('.partial');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def save(p,**v):
    q=p.with_suffix('.partial')
    with q.open('wb') as f:np.savez_compressed(f,**v)
    q.replace(p)
def table(p,v):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
def names(task):
    return load(MIX/'classes.json') if task=='mixed20' else load(SIDE/'2026-11-05_all_services/inventory.json')['classes']
def canonical(x):
    x=np.array(x,dtype='<i4',order='C',copy=True)
    live=x[:,1]!=0
    x[:,0]=x[:,0].clip(0,65000);x[:,2]=x[:,2].clip(1,1500)
    return x*live[:,None,:]
def keys(x):
    return np.ascontiguousarray(canonical(x)).reshape(len(x),90).view('V360').ravel()
def contains(q,index):
    p=np.searchsorted(index,q)
    return (p<len(index))&(index[np.minimum(p,len(index)-1)]==q)
