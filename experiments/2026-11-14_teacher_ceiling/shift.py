import numpy as np, collections
P=np.load('pool.npz'); X=P['X']; y=P['y']; mo=P['month']; CLS=list(P['classes']); CAT=P['CAT']; cols=list(P['cols'])
ss=X[:,30:60]; qp=X[:,60:90].astype(int); sz=np.abs(ss)
def top(a,k=3):
    c=collections.Counter(a.tolist()); n=len(a); return ' '.join(f'{int(v)}:{cnt/n*100:.0f}%' for v,cnt in c.most_common(k))
srv=ss<0; fs=np.argmax(srv,1); b3=np.where(srv.any(1),sz[np.arange(len(sz)),fs],0)
n_pk=(ss!=0).sum(1); lh=((qp&0x1F)>0); slh=(sz*(srv&lh)).sum(1)
for s in ['google-calendar','google-ads','google-usercontent','discord','youtube','instagram']:
    c=CLS.index(s); print('==',s)
    for m in (202501,202502,202503,202504):
        k=(y==c)&(mo==m)
        print(f"  {m} n={k.sum():6d} 0RTT {((qp[k]&2)>0).any(1).mean()*100:4.0f}% | first client size {top(sz[k,0])} | first server size {top(b3[k])} | ver {top(CAT[k,0]%100000,2)} | median pkts {np.median(n_pk[k]):.0f} | median server LH bytes {np.median(slh[k]):.0f} | scid len {top(X[k,cols.index('len_scid')],2)}")
