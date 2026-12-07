"""QUIC stage-aware feature analysis on CESNET-QUICEXT-25-XS (no neural training).
Stage boundary proxy (validated on own pcaps with QUIC long-header type bits):
  b = index of first client packet (DIR=+1) with SIZE<200 that follows at least one server packet.
Reads the audited PPI cache (IPT ms, DIR, SIZE) of experiments/2026-10-28_data_audit.
"""
from pathlib import Path
import ast, json, numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
AUD=ROOT/'experiments/2026-10-28_data_audit'
man=json.loads((AUD/'manifest.json').read_text()); enum={k:int(v) for k,v in man['enum'].items()}
meta=np.load(AUD/'meta.npy',mmap_mode='r'); ppi=np.load(AUD/'ppi.npy',mmap_mode='r')
cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())
SERV=cfg['cohorts']['google_included20']['classes']
PROV={s:('Google' if s.startswith('google') or s=='youtube' else s) for s in SERV}
MONTH={'202501':man['months'].index('202501'),'202504':man['months'].index('202504')}
PER=3000; rng=np.random.default_rng(20261110)

FEATS=[('A1_first_client_size','A'),('A2_client_initial_count','A'),
       ('B1_server_hs_bytes','B'),('B2_server_hs_packets','B'),('B3_first_server_size','B'),('B4_first_server_delay_ms','B'),
       ('C1_data_packets','C'),('C2_data_client_bytes','C'),('C3_data_server_bytes','C'),('C4_data_dir_changes','C'),
       ('C5_first_request_size','C'),('C6_max_server_burst','C'),('C7_data_median_ipt_ms','C')]

def feats(x):
    ipt,d,s=x[:,:,0].astype(float),x[:,:,1],x[:,:,2].astype(float)
    N=len(x); out=np.zeros((N,len(FEATS))); bidx=np.full(N,-1)
    for i in range(N):
        n=int((d[i]!=0).sum()); di=d[i,:n]; si=s[i,:n]; ti=ipt[i,:n]
        srv=np.flatnonzero(di<0)
        b=-1
        if len(srv):
            c=np.flatnonzero((di>0)&(si<200)&(np.arange(n)>srv[0]))
            if len(c): b=int(c[0])
        bidx[i]=b
        fs=srv[0] if len(srv) else n
        A2=int((di[:fs]>0).sum())
        B_end=b if b>=0 else n
        hs=(di[:B_end]<0)
        B1=si[:B_end][hs].sum(); B2=int(hs.sum())
        B3=si[fs] if fs<n else 0; B4=ti[:fs+1].sum() if fs<n else 0
        if b>=0:
            dd,ss,tt=di[b+1:],si[b+1:],ti[b+1:]
        else:
            dd,ss,tt=di[:0],si[:0],ti[:0]
        C1=len(dd); C2=ss[dd>0].sum(); C3=ss[dd<0].sum()
        C4=int((dd[1:]!=dd[:-1]).sum()) if len(dd)>1 else 0
        req=ss[(dd>0)&(ss>=200)]; C5=req[0] if len(req) else 0
        # server bursts
        mx=0;cur=0
        for k in range(len(dd)):
            cur=cur+ss[k] if dd[k]<0 else 0; mx=max(mx,cur)
        C7=float(np.median(tt)) if len(tt) else 0
        out[i]=[si[0],A2,B1,B2,B3,B4,C1,C2,C3,C4,C5,mx,C7]
    return out,bidx

def sample(month):
    mo=MONTH[month]; X=[];Y=[];B=[];ROWS=[]
    m=np.asarray(meta['month']); a=np.asarray(meta['app'])
    for k,sv in enumerate(SERV):
        idx=np.flatnonzero((m==mo)&(a==enum[sv]))
        pick=np.sort(rng.choice(idx,min(PER,len(idx)),replace=False))
        f,b=feats(np.asarray(ppi[pick])); X.append(f);Y.append(np.full(len(f),k));B.append(b);ROWS.append(pick)
    SAMPLE_ROWS[month]=np.concatenate(ROWS)
    return np.vstack(X),np.concatenate(Y),np.concatenate(B)
SAMPLE_ROWS={}

def qbins(train,nb=24):
    return [np.unique(np.quantile(train[:,j],np.linspace(0,1,nb+1)[1:-1])) for j in range(train.shape[1])]
def digit(X,edges): return np.column_stack([np.searchsorted(e,X[:,j],side='right') for j,e in enumerate(edges)])

def nb_fit(D,Y,C,cols,ncat):
    # ncat[j] = number of quantile bins actually present for feature j (len(edges)+1); Laplace smoothing over those bins only
    tabs=[]
    for j in cols:
        t=np.ones((C,ncat[j]))
        np.add.at(t,(Y,D[:,j]),1); tabs.append(np.log(t/t.sum(1,keepdims=True)))
    return tabs
def nb_pred(tabs,D,cols):
    return np.argmax(sum(t[:,D[:,j]].T for t,j in zip(tabs,cols)),axis=1)
def bal_acc(y,p,classes):
    return float(np.mean([np.mean(p[y==c]==c) for c in classes]))

def mi(y,x):
    # plug-in mutual information (bits) between labels y and discrete x, minus label-permutation mean (bias correction)
    def plug(yy):
        joint={}
        for a,b in zip(yy,x): joint[(a,b)]=joint.get((a,b),0)+1
        n=len(yy); py=np.bincount(yy)/n; px={}
        for (a,b),v in joint.items(): px[b]=px.get(b,0)+v
        return sum(v/n*np.log2((v/n)/(py[a]*px[b]/n)) for (a,b),v in joint.items())
    base=np.mean([plug(rng.permutation(y)) for _ in range(5)])
    return plug(y)-base

def main():
    Xtr,Ytr,Btr=sample('202501'); Xte,Yte,Bte=sample('202504')
    edges=qbins(Xtr); Dtr=digit(Xtr,edges); Dte=digit(Xte,edges); NCAT=[len(e)+1 for e in edges]
    google=[k for k,s in enumerate(SERV) if PROV[s]=='Google']; other=[k for k in range(len(SERV)) if k not in google]
    groups={'mixed20':list(range(len(SERV))),'google15':google,'nongoogle5':other}
    sets={'handshake(A+B)':[j for j,(n,g) in enumerate(FEATS) if g in 'AB'],
          'data(C)':[j for j,(n,g) in enumerate(FEATS) if g=='C'],
          'all(A+B+C)':list(range(len(FEATS)))}
    res={'boundary_found_rate':{'202501':float((Btr>=0).mean()),'202504':float((Bte>=0).mean())},
         'boundary_index_median':{'202501':float(np.median(Btr[Btr>=0])),'202504':float(np.median(Bte[Bte>=0]))},
         'boundary_index_p10_p90':[float(np.percentile(Btr[Btr>=0],10)),float(np.percentile(Btr[Btr>=0],90))],
         'n_train':int(len(Ytr)),'n_test':int(len(Yte)),'per_service_cap':PER,'naive_bayes':{},'mutual_information_bits':{}}
    for gname,cl in groups.items():
        mtr=np.isin(Ytr,cl); mte=np.isin(Yte,cl)
        remap={c:i for i,c in enumerate(cl)}
        ytr=np.array([remap[v] for v in Ytr[mtr]]); yte=np.array([remap[v] for v in Yte[mte]])
        res['naive_bayes'][gname]={'chance':1/len(cl)}
        for sname,cols in sets.items():
            t=nb_fit(Dtr[mtr],ytr,len(cl),cols,NCAT); p=nb_pred(t,Dte[mte],cols)
            res['naive_bayes'][gname][sname]=bal_acc(yte,p,range(len(cl)))
        # per-feature MI on train month
        res['mutual_information_bits'][gname]={'H_Y':float(np.log2(len(cl)))}
        for j,(n,g) in enumerate(FEATS):
            res['mutual_information_bits'][gname][n]=float(mi(ytr,Dtr[mtr][:,j]))
    # provider-level on mixed20: Google vs five other providers (6 classes)
    provs=sorted(set(PROV.values())); pmap={s:provs.index(PROV[s]) for s in SERV}
    ptr=np.array([pmap[SERV[v]] for v in Ytr]); pte=np.array([pmap[SERV[v]] for v in Yte])
    # balance Google by weighting via sampling: subsample Google rows to PER
    def bal(y,X):
        keep=[]
        for c in range(len(provs)):
            ii=np.flatnonzero(y==c); keep.append(rng.choice(ii,min(PER,len(ii)),replace=False))
        k=np.sort(np.concatenate(keep)); return y[k],X[k]
    ptrb,Dtrb=bal(ptr,Dtr); pteb,Dteb=bal(pte,Dte)
    res['naive_bayes']['provider6']={'chance':1/len(provs),'providers':provs}
    for sname,cols in sets.items():
        t=nb_fit(Dtrb,ptrb,len(provs),cols,NCAT); p=nb_pred(t,Dteb,cols)
        res['naive_bayes']['provider6'][sname]=bal_acc(pteb,p,range(len(provs)))
    # per-service medians and pairwise overlap of B1 (server handshake bytes)
    med={}
    for k,s in enumerate(SERV):
        r=Xtr[Ytr==k]
        med[s]={n:float(np.median(r[:,j])) for j,(n,g) in enumerate(FEATS)}
        med[s]['boundary_found']=float((Btr[Ytr==k]>=0).mean())
    res['per_service_median_202501']=med
    def overlap(a,b,j,nb=60):
        lo,hi=np.percentile(np.concatenate([a[:,j],b[:,j]]),[0.5,99.5]); e=np.linspace(lo,hi,nb+1)
        pa=np.histogram(np.clip(a[:,j],lo,hi),e)[0]/len(a); pb=np.histogram(np.clip(b[:,j],lo,hi),e)[0]/len(b)
        return float(np.minimum(pa,pb).sum())
    pairs=[('google-drive','google-www'),('google-drive','youtube'),('google-www','google-docs'),('youtube','google-usercontent'),
           ('snapchat','spotify'),('instagram','tiktok'),('discord','snapchat'),('google-www','instagram')]
    jB1=[n for n,g in FEATS].index('B1_server_hs_bytes'); jB3=[n for n,g in FEATS].index('B3_first_server_size')
    jC3=[n for n,g in FEATS].index('C3_data_server_bytes'); jC5=[n for n,g in FEATS].index('C5_first_request_size')
    res['pair_overlap_202501']={f'{a}|{b}':{k:overlap(Xtr[Ytr==SERV.index(a)],Xtr[Ytr==SERV.index(b)],j) for k,j in
        [('B1',jB1),('B3',jB3),('C3',jC3),('C5',jC5)]} for a,b in pairs}
    np.savez_compressed(HERE/'stage_features_sample.npz',Xtr=Xtr.astype('f4'),Ytr=Ytr,Btr=Btr,Xte=Xte.astype('f4'),Yte=Yte,Bte=Bte,
                        rows_tr=SAMPLE_ROWS['202501'],rows_te=SAMPLE_ROWS['202504'],ids_tr=np.asarray(meta['id'])[SAMPLE_ROWS['202501']],ids_te=np.asarray(meta['id'])[SAMPLE_ROWS['202504']],
                        feats=np.array([n for n,g in FEATS]),services=np.array(SERV))
    (HERE/'stage_results.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
    print(json.dumps({k:res[k] for k in ['boundary_found_rate','boundary_index_median','boundary_index_p10_p90','naive_bayes','pair_overlap_202501']},indent=1,ensure_ascii=False))
    for g in res['mutual_information_bits']: print(g,{k:round(v,3) for k,v in res['mutual_information_bits'][g].items()})
if __name__=='__main__': main()
