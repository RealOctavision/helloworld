"""Do baseline model errors concentrate in a flow type? Types from plaintext long-header flags (QUIC_PACKETS).
R = 0-RTT flag seen in the first 30 datagrams (resumed connection); F = Initial first + client Handshake seen, no 0-RTT; U = other."""
from pathlib import Path
import numpy as np, json
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
z=np.load(HERE/'types.npz')
CLS=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())['cohorts']['google_included20']['classes']
EV=ROOT/'experiments/2026-10-30_midterm_restart/main_recovered/evaluation_083e2ab53fa66d6f/extracted/main_evaluation/202504'
def ftype(qp,d=None):
    q=qp.astype(int); valid=q!=0
    r=((q&2)>0).any(1); init=(q[:,0]&1)>0
    hs=((q&4)>0).any(1)
    t=np.where(r,'R',np.where(init&hs,'F','U')); return t
y=z['eval_y']; ty=ftype(z['eval_qp']); C=len(CLS)
res={'n':int(len(y)),'type_share_eval':{k:float((ty==k).mean()) for k in 'RFU'}}
tr_t=np.concatenate([ftype(z[f'tr{s}_qp']) for s in range(201,206)]); tr_y=np.concatenate([z[f'tr{s}_y'] for s in range(201,206)])
res['type_share_train']={k:float((tr_t==k).mean()) for k in 'RFU'}
res['per_service_R_share']={CLS[c]:{'train':float((tr_t[tr_y==c]=='R').mean()),'eval':float((ty[y==c]=='R').mean()),'n_eval':int((y==c).sum())} for c in range(C)}
def macro_f1(yt,yp,classes):
    f=[]
    for c in classes:
        tp=((yt==c)&(yp==c)).sum(); fp=((yt!=c)&(yp==c)).sum(); fn=((yt==c)&(yp!=c)).sum()
        f.append(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0)
    return float(np.mean(f))
def recall_by(yt,yp,mask):
    out=[]
    for c in range(C):
        m=mask&(yt==c)
        out.append(float((yp[m]==c).mean()) if m.sum()>=30 else np.nan)
    return np.array(out)
res['models']={}
for M in ['M0','M2','M3','M5']:
    acc={k:[] for k in ['f1_all','f1_R','f1_F','rec_R','rec_F','acc_R','acc_F','acc_U']}; recR=[];recF=[]
    for s in range(201,206):
        p=np.load(EV/f'{M}_s{s}_n200/predictions.npz'); assert np.array_equal(p['id'],z['eval_id']); yp=p['predicted_label']
        acc['f1_all'].append(macro_f1(y,yp,range(C)))
        for k in 'RF':
            m=ty==k; acc['f1_'+k].append(macro_f1(y[m],yp[m],range(C))); r=recall_by(y,yp,m); (recR if k=='R' else recF).append(r)
            acc['acc_'+k].append(float((yp[m]==y[m]).mean()))
        acc['acc_U'].append(float((yp[ty=='U']==y[ty=='U']).mean()))
    recR=np.nanmean(np.array(recR),0); recF=np.nanmean(np.array(recF),0); both=~np.isnan(recR)&~np.isnan(recF)
    res['models'][M]={k:float(np.mean(v)) for k,v in acc.items() if v}
    res['models'][M]['balanced_recall_R']=float(recR[both].mean()); res['models'][M]['balanced_recall_F']=float(recF[both].mean())
    res['models'][M]['per_service_recall']={CLS[c]:{'R':None if np.isnan(recR[c]) else float(recR[c]),'F':None if np.isnan(recF[c]) else float(recF[c])} for c in range(C)}
(HERE/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
print('eval share',{k:round(v*100,1) for k,v in res['type_share_eval'].items()},'train share',{k:round(v*100,1) for k,v in res['type_share_train'].items()})
print('service: R share train -> eval')
for s,v in res['per_service_R_share'].items(): print(f"  {s:22s} {v['train']*100:5.1f} -> {v['eval']*100:5.1f}  (n={v['n_eval']})")
for M,v in res['models'].items(): print(M,{k:round(x*100,1) for k,x in v.items() if not isinstance(x,dict)})
print('per-service recall R/F  M2 | M5')
for s in CLS:
    a=res['models']['M2']['per_service_recall'][s]; b=res['models']['M5']['per_service_recall'][s]
    f=lambda x:'  -  ' if x is None else f'{x*100:5.1f}'
    print(f"  {s:22s} M2 R {f(a['R'])} F {f(a['F'])} | M5 R {f(b['R'])} F {f(b['F'])}")
