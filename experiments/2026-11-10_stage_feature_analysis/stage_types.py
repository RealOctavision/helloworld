"""Step 3: discriminability with per-datagram QUIC type membership instead of a single contiguous boundary.
Datagram groups: LH = at least one long-header type flag (Initial/0-RTT/Handshake/Retry/VN) detected;
noLH = no long-header type detected (value 128/0; mostly short header, not proven 1-RTT).
Same probe protocol as stage_features.py (Jan fit -> Apr balanced accuracy, 24-quantile bins, naive Bayes).
MI is normalised by the actual label entropy of the sample (fixes the log2(C) shortcut)."""
from pathlib import Path
import json, sys, numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import stage_features as SF
ROOT=HERE.parents[1]
z=np.load(HERE/'stage_features_sample.npz'); t=np.load(HERE/'quic_types_sample.npz')
ppi=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')
TF=[('A1_first_client_size','A'),('B1t_server_LH_bytes','B'),('B2t_server_LH_datagrams','B'),('B3_first_server_size','B'),('B4_first_server_delay_ms','B'),
    ('C1t_noLH_datagrams','C'),('C2t_noLH_client_bytes','C'),('C3t_noLH_server_bytes','C'),('C4t_noLH_dir_changes','C'),('C5t_first_noLH_request','C'),
    ('C6t_max_noLH_server_burst','C'),('C7t_noLH_median_ipt','C'),
    ('T1_client_initial','T'),('T2_server_initial','T'),('T3_client_handshake','T'),('T4_server_handshake','T'),('T5_server_coalesced_IH','T'),
    ('T6_zero_rtt','T'),('T7_last_LH_position','T')]
def feats(X,QP):
    out=np.zeros((len(X),len(TF)))
    for i in range(len(X)):
        ipt,d,s=X[i,:,0].astype(float),X[i,:,1],X[i,:,2].astype(float); k=int((d!=0).sum()); ipt,d,s=ipt[:k],d[:k],s[:k]; q=QP[i,:k].astype(int)
        lh=(q&0x1F)>0; srv=d<0; cli=d>0
        fs=np.flatnonzero(srv); fs=fs[0] if len(fs) else k
        B3=s[fs] if fs<k else 0; B4=ipt[:fs+1].sum() if fs<k else 0
        nl=~lh; dn,sn,tn=d[nl],s[nl],ipt[nl]
        C4=int((dn[1:]!=dn[:-1]).sum()) if len(dn)>1 else 0
        req=sn[(dn>0)&(sn>=200)]; C5=req[0] if len(req) else 0
        mx=cur=0
        for j in range(k):  # strictly consecutive no-long-header server datagrams; any client or long-header datagram ends the run
            cur=cur+s[j] if (srv[j] and nl[j]) else 0; mx=max(mx,cur)
        C7=float(np.median(tn)) if len(tn) else 0
        last=np.flatnonzero(lh); T7=last[-1]+1 if len(last) else 0
        out[i]=[s[0] if k else 0, s[srv&lh].sum(), int((srv&lh).sum()), B3, B4,
                int(nl.sum()), sn[dn>0].sum(), sn[dn<0].sum(), C4, C5, mx, C7,
                int((cli&((q&1)>0)).sum()), int((srv&((q&1)>0)).sum()), int((cli&((q&4)>0)).sum()), int((srv&((q&4)>0)).sum()),
                int((srv&((q&5)==5)).sum()), int(((q&2)>0).sum()), T7]
    return out
Xtr=feats(np.asarray(ppi[z['rows_tr']]),t['QP_tr']); Xte=feats(np.asarray(ppi[z['rows_te']]),t['QP_te'])
Ytr,Yte=z['Ytr'],z['Yte']
# proxy-feature matrices from the earlier analysis, for a like-for-like comparison
Ptr,Pte=z['Xtr'].astype(float),z['Xte'].astype(float); PF=SF.FEATS
def disc(Xa,Xb): e=SF.qbins(Xa); return SF.digit(Xa,e),SF.digit(Xb,e),[len(x)+1 for x in e]
Dtr,Dte,NT=disc(Xtr,Xte); PDtr,PDte,NP=disc(Ptr,Pte)
idx=lambda F,g: [j for j,(n,gg) in enumerate(F) if gg in g]
SETS={'proxy A+B':('P',idx(PF,'AB')),'proxy C':('P',idx(PF,'C')),'proxy A+B+C':('P',idx(PF,'ABC')),
      'type LH 크기·시간 (A1+B)':('T',idx(TF,'AB')),'type noLH (C)':('T',idx(TF,'C')),'type 유형 패턴 (T)':('T',idx(TF,'T')),
      'type A+B+C':('T',idx(TF,'ABC')),'type A+B+C+T':('T',idx(TF,'ABCT')),
      'type 유형 무관 초기값 (A1+B3+B4)':('T',[j for j,(n,_) in enumerate(TF) if n in ('A1_first_client_size','B3_first_server_size','B4_first_server_delay_ms')])}
SERV=SF.SERV; google=[k for k,s in enumerate(SERV) if SF.PROV[s]=='Google']; other=[k for k in range(len(SERV)) if k not in google]
GROUPS={'nongoogle5':other,'google15':google,'mixed20':list(range(len(SERV)))}
rng=np.random.default_rng(20261110)
res={'nb':{},'mi':{},'n_train':int(len(Ytr)),'n_test':int(len(Yte))}
def entropy(y): p=np.bincount(y)/len(y); p=p[p>0]; return float(-(p*np.log2(p)).sum())
for g,cl in GROUPS.items():
    mtr=np.isin(Ytr,cl); mte=np.isin(Yte,cl); rm={c:i for i,c in enumerate(cl)}
    ytr=np.array([rm[v] for v in Ytr[mtr]]); yte=np.array([rm[v] for v in Yte[mte]])
    res['nb'][g]={'chance':1/len(cl)}
    for name,(src,cols) in SETS.items():
        A,B,NC=(PDtr,PDte,NP) if src=='P' else (Dtr,Dte,NT)
        tab=SF.nb_fit(A[mtr],ytr,len(cl),cols,NC); res['nb'][g][name]=SF.bal_acc(yte,SF.nb_pred(tab,B[mte],cols),range(len(cl)))
    H=entropy(ytr); res['mi'][g]={'H_Y_actual':H,'log2C':float(np.log2(len(cl)))}
    for j,(n,_) in enumerate(PF): res['mi'][g]['proxy:'+n]=float(SF.mi(ytr,PDtr[mtr][:,j]))/H
    for j,(n,_) in enumerate(TF): res['mi'][g]['type:'+n]=float(SF.mi(ytr,Dtr[mtr][:,j]))/H
# provider-level (Google + 5 providers), balanced subsample as before
provs=sorted(set(SF.PROV.values())); pm={s:provs.index(SF.PROV[s]) for s in SERV}
ptr=np.array([pm[SERV[v]] for v in Ytr]); pte=np.array([pm[SERV[v]] for v in Yte])
def bal(y):
    k=[rng.choice(np.flatnonzero(y==c),min(SF.PER,(y==c).sum()),replace=False) for c in range(len(provs))]; return np.sort(np.concatenate(k))
ktr,kte=bal(ptr),bal(pte); res['nb']['provider6']={'chance':1/len(provs)}
for name,(src,cols) in SETS.items():
    A,B,NC=(PDtr,PDte,NP) if src=='P' else (Dtr,Dte,NT)
    tab=SF.nb_fit(A[ktr],ptr[ktr],len(provs),cols,NC); res['nb']['provider6'][name]=SF.bal_acc(pte[kte],SF.nb_pred(tab,B[kte],cols),range(len(provs)))
med={}
for k,s in enumerate(SERV):
    r=Xtr[Ytr==k]; med[s]={n:float(np.median(r[:,j])) for j,(n,_) in enumerate(TF)}
res['per_service_median_202501']=med
(HERE/'stage_types_results.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
for g in res['nb']: print(g,{k:(round(v*100,1) if isinstance(v,float) else v) for k,v in res['nb'][g].items()})
for g in GROUPS: print(g,'H_Y',round(res['mi'][g]['H_Y_actual'],3),'log2C',round(res['mi'][g]['log2C'],3))
