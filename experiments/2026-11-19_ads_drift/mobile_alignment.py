"""Do mobile packets that split the same payload improve cross-site service recognition?"""
from itc_sources import D as SRC
from history_rows import D
from itc_score import one,met
from shared import *
from scipy.special import softmax
import ctypes,subprocess,tempfile
def representations(x):
    signed=np.asarray(x[:,1]*x[:,2],'i4');burst=np.zeros_like(signed)
    for i,row in enumerate(signed):
        v=row[row!=0];bound=np.flatnonzero(np.r_[True,(v[1:]>0)!=(v[:-1]>0)]);a=np.add.reduceat(v,bound);burst[i,:len(a)]=a
    return signed,burst
def run():
    with np.load(SRC/'cohort.npz') as f:x,y,site,cap=(f[k] for k in ('X','y','site','capture'))
    training=np.flatnonzero(np.isin(site,['A','B','E']));held=np.flatnonzero(np.isin(site,['C','D']))
    train=np.ascontiguousarray(training,'i4');T=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');F=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)/'alignment.dylib';subprocess.run(['clang++','-std=c++17','-O3','-shared','-fPIC',str(P/'mobile_alignment.cpp'),'-o',str(dest)],check=True)
        lib=ctypes.CDLL(str(dest));fn=lib.compare_sequences;fn.argtypes=[T,ctypes.c_int,T,ctypes.c_int,ctypes.c_int,F];fn.restype=None
        signed,burst=representations(x);views={}
        for k,v,mode in [('ordered',signed,0),('merge',signed,1),('bursts',burst,0)]:
            a=np.ascontiguousarray(v);out=np.empty((len(x),len(train)),'f4');fn(a,len(x),train,len(train),mode,out)
            assert np.allclose(np.diag(out[train]),0) and np.allclose(out[train],out[train].T,atol=1.e-6);views[k]=out
        views['combined']=(views['merge']+views['bursts'])/2.
    support=np.unique(y[training])
    def classify(tr,te):
        ref=np.flatnonzero(np.isin(train,tr));result={}
        for k,dist in views.items():
            a=dist[np.ix_(te,ref)];classes=np.unique(y[tr]);by=[]
            for c in classes:
                blocks=[a[:,(y[train[ref]]==c)&(cap[train[ref]]==cid)].min(1) for cid in np.unique(cap[tr][y[tr]==c])]
                by.append(np.sort(np.array(blocks).T,axis=1))
            for num in (1,3):
                z=np.column_stack([-b[:,:num].mean(1) for b in by])
                for power in (0.,.01,.04,.08):
                    prior=np.array([(y[tr]==c).mean() for c in classes]);result[k,num,power]=classes[(z+power*np.log(prior)).argmax(1)]
        return result
    panels={}
    for s in 'ABE':
        at=np.flatnonzero(site==s);src=training[site[training]!=s]
        for k,p in classify(src,at).items():panels.setdefault(k,[]).append((y[at],p))
    win={}
    for method in views:
        def quality(k):
            yy=np.concatenate([a for a,b in panels[k]]);p=np.concatenate([b for a,b in panels[k]]);v=met(yy,p,support);return v['accuracy'],v['f1_supported']
        win[method]=max([k for k in panels if k[0]==method],key=quality)
    final=max(win,key=lambda m:quality(win[m]));dump(D/'mobile_alignment_lock.json',dict(source='A/B/E leave one site out',winner=final,choices=win,source_rows=len(training)))
    preds=classify(training,held);baseline=np.load(SRC/'verification_prediction.npy');res={}
    for label,mask in [('CD',np.ones(len(held),bool)),('C',site[held]=='C'),('D',site[held]=='D')]:
        r=held[mask];res[label]={m:one(y[r],preds[v][mask],baseline[mask],cap[r]) for m,v in win.items()}
    dump(D/'mobile_alignment.json',dict(selected=final,target_rows=len(held),sets=res))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
