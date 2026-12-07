"""Fast tree-model probe (sklearn HistGradientBoosting): which information and which training data raise April mixed20 performance?
Not a proposed model; a measuring tool. Test = the same 379,194 April flows as the baseline report (natural frequencies)."""
from pathlib import Path
import numpy as np, json, sys, time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
HERE=Path(__file__).resolve().parent
P=np.load(HERE/'pool.npz'); X=P['X']; CAT=P['CAT']; y=P['y']; mo=P['month']; cols=list(P['cols']); cats=list(P['cats']); CLS=list(P['classes']); C=len(CLS)
ci={c:i for i,c in enumerate(cols)}
ipt=X[:,0:30]; ss=X[:,30:60]; qp=X[:,60:90].astype(int); valid=ss!=0; lh=(qp&0x1F)>0; srv=ss<0; cli=ss>0; sz=np.abs(ss)
ENG=np.column_stack([valid.sum(1),(lh&valid).sum(1),(srv&lh)@np.ones(30),(sz*(srv&lh)).sum(1),(sz*(cli&lh)).sum(1),(sz*(srv&~lh&valid)).sum(1),(sz*(cli&~lh&valid)).sum(1),
    ((qp&1)>0).sum(1),((qp&4)>0).sum(1),((qp&2)>0).sum(1),((qp&5)==5).sum(1),np.where(lh.any(1),30-np.argmax(lh[:,::-1],1),0),
    np.where(srv.any(1),np.take_along_axis(sz,np.argmax(srv,1)[:,None],1)[:,0],0),np.where(srv.any(1),np.take_along_axis(np.cumsum(ipt,1),np.argmax(srv,1)[:,None],1)[:,0],0)]).astype(np.float32)
RTYPE=((qp&2)>0).any(1)
tr_all=mo<202504; te=mo==202504
def rank_encode(col,mask):
    v,cnt=np.unique(col[mask],return_counts=True); order=v[np.argsort(-cnt)][:250]; m={k:i+1 for i,k in enumerate(order)}
    return np.array([m.get(k,0) for k in col],dtype=np.float32)
CATENC={c:rank_encode(CAT[:,j],tr_all) for j,c in enumerate(cats) if c!='sni'}
G={'ppi':list(range(60)),'type':list(range(60,90)),
   'hdr_num':[ci[c] for c in ['PPI_LEN','PPI_ROUNDTRIPS','PPI_DURATION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','QUIC_MULTIPLEXED','len_occid','len_oscid','len_scid','len_retry_scid']],
   'flow_end':[ci[c] for c in ['BYTES','BYTES_REV','PACKETS','PACKETS_REV','DURATION','FLOW_ENDREASON_IDLE','FLOW_ENDREASON_ACTIVE','FLOW_ENDREASON_OTHER']]+[i for i,c in enumerate(cols) if c.startswith('ph_')],
   'tls':[i for i,c in enumerate(cols) if c.startswith('tls_')]}
def build(parts):
    mats=[];catidx=[];n=0
    for p in parts:
        if p in G: m=X[:,G[p]]
        elif p=='eng': m=ENG
        elif p=='hdr_cat': m=np.column_stack([CATENC['quic_version'],CATENC['quic_client_version']]); catidx+=[n,n+1]
        elif p=='ua': m=CATENC['user_agent'][:,None]; catidx+=[n]
        elif p=='infra': m=np.column_stack([CATENC['dst_asn'],CATENC['dst_subnet'],CATENC['dst_country']]); catidx+=[n,n+1,n+2]
        mats.append(m); n+=m.shape[1]
    return np.concatenate(mats,1),catidx
def metrics(yt,yp):
    f=[];r=[];pr=[]
    for c in range(C):
        tp=((yt==c)&(yp==c)).sum(); fp=((yt!=c)&(yp==c)).sum(); fn=((yt==c)&(yp!=c)).sum()
        f.append(2*tp/max(2*tp+fp+fn,1)); r.append(tp/max(tp+fn,1)); pr.append(tp/max(tp+fp,1))
    return dict(macro_f1=float(np.mean(f))*100,balanced_recall=float(np.mean(r))*100,accuracy=float((yt==yp).mean())*100,f1=f,recall=r,precision=pr)
def fit_eval(parts,train_idx,seed=0,iters=150,balanced=False,ret=False):
    M,catidx=build(parts); t0=time.time()
    clf=HGB(max_iter=iters,learning_rate=0.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,class_weight='balanced' if balanced else None,categorical_features=catidx or None,random_state=seed)
    clf.fit(M[train_idx],y[train_idx]); pp=clf.predict_proba(M[te]); yp=clf.classes_[pp.argmax(1)]
    m=metrics(y[te],yp); m['sec']=round(time.time()-t0,1); m['n_train']=int(len(train_idx))
    return (m,pp,clf) if ret else m
if __name__=='__main__':
    idx=np.flatnonzero(tr_all); m=fit_eval(['ppi'],idx); print({k:v for k,v in m.items() if not isinstance(v,list)})
