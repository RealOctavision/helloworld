"""Follow-ups: (A) does a service's training 0-RTT share predict which flow type the model recognises?
(B) monthly 0-RTT share over the 12 months, (C) how much of the April score is explained by the type-mix shift (reweighting),
(D) same asymmetry on the January hold-out."""
from pathlib import Path
import numpy as np, json, tables
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
z=np.load(HERE/'types.npz'); R0=json.loads((HERE/'results.json').read_text())
cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())['cohorts']['google_included20']; CLS=cfg['classes']; CODES=cfg['codes']; C=len(CLS)
EV=ROOT/'experiments/2026-10-30_midterm_restart/main_recovered/evaluation_083e2ab53fa66d6f/extracted/main_evaluation/202504'
out={}
# (A)
tr=np.array([R0['per_service_R_share'][s]['train'] for s in CLS])
for M in ['M2','M5']:
    d=np.array([np.nan if None in (R0['models'][M]['per_service_recall'][s]['R'],R0['models'][M]['per_service_recall'][s]['F']) else R0['models'][M]['per_service_recall'][s]['R']-R0['models'][M]['per_service_recall'][s]['F'] for s in CLS])
    ok=~np.isnan(d); r=np.corrcoef(tr[ok],d[ok])[0,1]
    rk=lambda a:np.argsort(np.argsort(a)); rho=np.corrcoef(rk(tr[ok]),rk(d[ok]))[0,1]
    out[f'A_corr_{M}']={'pearson':float(r),'spearman':float(rho),'n':int(ok.sum())}
# (B) monthly share from the original file (QUIC_ZERO_RTT>0 agrees with the flag in 99.8% of April flows)
SRC=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
cnt={}; 
with tables.open_file(SRC,'r') as h:
    for nd in h.root.flows._f_iter_nodes():
        mo=nd.name[1:7]; app=nd.col('APP'); zr=nd.col('QUIC_ZERO_RTT')>0
        c=cnt.setdefault(mo,np.zeros((C,2)))
        for k,code in enumerate(CODES):
            m=app==code; c[k,0]+=m.sum(); c[k,1]+=(m&zr).sum()
months=sorted(cnt); share=np.array([cnt[m][:,1]/np.maximum(cnt[m][:,0],1) for m in months])
G=[k for k,s in enumerate(CLS) if s.startswith('google') or s=='youtube']; NG=[k for k in range(C) if k not in G]
out['B_monthly']={'months':months,'service_mean_all':share.mean(1).tolist(),'service_mean_google15':share[:,G].mean(1).tolist(),'service_mean_nongoogle5':share[:,NG].mean(1).tolist(),
                  'natural':[float(cnt[m][:,1].sum()/cnt[m][:,0].sum()) for m in months],'per_service':{CLS[k]:share[:,k].tolist() for k in range(C)}}
# (C) reweight April so that each service has its training type mix
q=z['eval_qp'].astype(int); ty=np.where(((q&2)>0).any(1),1,0); y=z['eval_y']
w=np.ones(len(y))
for c in range(C):
    m=y==c; pe=ty[m].mean(); pt=tr[c]
    if 0<pe<1: w[m&(ty==1)]=pt/pe; w[m&(ty==0)]=(1-pt)/(1-pe)
def wf1(yt,yp,w):
    f=[]
    for c in range(C):
        tp=w[(yt==c)&(yp==c)].sum(); fp=w[(yt!=c)&(yp==c)].sum(); fn=w[(yt==c)&(yp!=c)].sum(); f.append(2*tp/(2*tp+fp+fn))
    return float(np.mean(f))
out['C_reweight']={}
for M in ['M0','M2','M3','M5']:
    a=[];b=[]
    for s in range(201,206):
        yp=np.load(EV/f'{M}_s{s}_n200/predictions.npz')['predicted_label']; a.append(wf1(y,yp,np.ones(len(y)))); b.append(wf1(y,yp,w))
    out['C_reweight'][M]={'april':float(np.mean(a)),'april_reweighted_to_train_mix':float(np.mean(b)),'delta_pp':float((np.mean(b)-np.mean(a))*100),'positive_seeds':int(sum(x>y_ for x,y_ in zip(b,a)))}
# (D) January hold-out
JD=ROOT/'experiments/2026-10-31_same_month_evaluation/google_included20'
j=np.load(JD/'january_holdout.npz'); ids=j['id']; order=np.argsort(ids); sid=ids[order]; zr=np.zeros(len(ids),bool); seen=np.zeros(len(ids),bool)
with tables.open_file(SRC,'r') as h:
    for nd in h.root.flows._f_iter_nodes():
        if not nd.name.startswith('D202501'): continue
        rid=nd.col('ID'); pos=np.searchsorted(sid,rid); okp=np.minimum(pos,len(sid)-1); hit=(pos<len(sid))&(sid[okp]==rid)
        if hit.any(): w_=np.flatnonzero(hit); ii=order[pos[w_]]; zr[ii]=nd.read_coordinates(w_,field='QUIC_ZERO_RTT')>0; seen[ii]=True
assert seen.all(); jy=j['y']; out['D_january']={'n':int(len(jy)),'R_share':float(zr.mean())}
for M in ['M2','M5']:
    recR=[];recF=[];f1=[]
    for s in range(201,206):
        p=np.load(JD/'predictions'/f'{M}_s{s}_n200'/'predictions.npz'); assert np.array_equal(p['id'],ids); yp=p['predicted_label']
        f1.append(wf1(jy,yp,np.ones(len(jy))))
        recR.append([ (yp[(jy==c)&zr]==c).mean() if ((jy==c)&zr).sum()>=20 else np.nan for c in range(C)])
        recF.append([ (yp[(jy==c)&~zr]==c).mean() if ((jy==c)&~zr).sum()>=20 else np.nan for c in range(C)])
    recR=np.nanmean(recR,0); recF=np.nanmean(recF,0)
    out['D_january'][M]={'macro_f1':float(np.mean(f1)),'per_service':{CLS[c]:[None if np.isnan(recR[c]) else float(recR[c]),None if np.isnan(recF[c]) else float(recF[c])] for c in range(C)}}
(HERE/'results2.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('A',out['A_corr_M2'],out['A_corr_M5'])
print('B months',months); 
for k in ['natural','service_mean_all','service_mean_google15','service_mean_nongoogle5']: print(' ',k,[round(v*100,1) for v in out['B_monthly'][k]])
print('C',{m:{k:round(v*100,2) if 'april' in k else round(v,2) for k,v in d.items()} for m,d in out['C_reweight'].items()})
print('D Jan R share',round(out['D_january']['R_share']*100,1),{M:round(out['D_january'][M]['macro_f1']*100,1) for M in ['M2','M5']})
for s in ['google-gstatic','google-play','google-authentication','google-calendar','google-usercontent','tiktok']:
    print('  ',s,'Jan M2 R/F',[None if v is None else round(v*100,1) for v in out['D_january']['M2']['per_service'][s]],'M5 R/F',[None if v is None else round(v*100,1) for v in out['D_january']['M5']['per_service'][s]])
