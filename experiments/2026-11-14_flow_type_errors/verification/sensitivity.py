"""Targeted sensitivity: capture length, multiplexing, uncertainty, and reporting consistency."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[3];P=Path(__file__).resolve().parent;B=ROOT/'experiments/2026-10-30_midterm_restart';E=B/'main_recovered/evaluation_083e2ab53fa66d6f/extracted/main_evaluation/202504';J=ROOT/'experiments/2026-10-31_same_month_evaluation/google_included20'
read=lambda p:dict(np.load(p));r=json.loads((P/'recalls.json').read_text());cs=r['classes'];C=len(cs);tr=np.mean(r['train_R_share_per_seed'],axis=0);a=read(P/'attached.npz');rng=np.random.default_rng(1442);out={};recs={}
for mo,path,ev in [('jan',J/'january_holdout.npz',J/'predictions'),('apr',B/'prepared/google_included20/evaluation_202504.npz',E)]:
 d=read(path);y=d['y'];R=a[mo+'_r'];n=len(y);ok={k:np.array([read(ev/f'M{k}_s{s}_n200/predictions.npz')['predicted_label']==y for s in range(201,206)]).mean(0) for k in [2,3,5]};recs[mo]={}
 for label,mask in [('all',np.ones(n,bool)),('not_multiplexed',a[mo+'_multiplexed']==0),('version1_not_multiplexed',(a[mo+'_version']==1)&(a[mo+'_multiplexed']==0)),('length30',d['length']==30)]:
  rr={};sup=np.array([[(mask&(y==c)&(R==t)).sum() for t in [False,True]] for c in range(C)]);eligible=(sup>=20).all(1)
  for model in ok:
   rs=np.array([[ok[model][mask&(y==c)&(R==t)].mean() if (mask&(y==c)&(R==t)).any() else np.nan for t in [False,True]] for c in range(C)]);rr[model]=rs
  out[mo+'_'+label]={'n':int(mask.sum()),'n_classes_supported':int(eligible.sum()),'models':{f'M{k}':{'r':float(np.corrcoef(tr[eligible],(rr[k][:,1]-rr[k][:,0])[eligible])[0,1]),'mean_absolute_type_gap_pp':float(abs(rr[k][:,1]-rr[k][:,0])[eligible].mean()*100)} for k in ok}}
  recs[mo][label]=rr
 # Within each service, same coarse observed-length distribution for R and N.
 bins=np.digitize(d['length'],[6,11,16,21,30]);diff={k:np.full(C,np.nan) for k in ok};cover=[]
 for c in range(C):
  num={k:0. for k in ok};den=0.;kept=0
  for b in range(6):
   m=(y==c)&(bins==b);m0=m&~R;m1=m&R
   if min(m0.sum(),m1.sum())<20:continue
   weight=m.sum();den+=weight;kept+=weight
   for k in ok:num[k]+=weight*(ok[k][m1].mean()-ok[k][m0].mean())
  if den:
   for k in ok:diff[k][c]=num[k]/den
  cover.append(kept/int((y==c).sum()))
 eligible=np.isfinite(diff[2]);out[mo+'_length_matched']={'bins':['1-5','6-10','11-15','16-20','21-29','30'],'min_per_type_in_bin':20,'classes_supported':int(eligible.sum()),'service_coverage_fraction':cover,'models':{f'M{k}':{'r':float(np.corrcoef(tr[eligible],diff[k][eligible])[0,1]),'mean_absolute_type_gap_pp':float(abs(diff[k][eligible]).mean()*100)} for k in ok}}
# Paired bootstrap over the same 19 services for r(student)-r(teacher).
rr=r['results']['apr'];elig=(np.array(rr['R']['support'])>=30)&(np.array(rr['F']['support'])>=30);x=tr[elig];d2=(np.mean(rr['R']['recall']['M2'],0)-np.mean(rr['F']['recall']['M2'],0))[elig];d5=(np.mean(rr['R']['recall']['M5'],0)-np.mean(rr['F']['recall']['M5'],0))[elig];ix=rng.integers(0,len(x),(20000,len(x)))
def corrs(x,y):
 x=x-x.mean(-1,keepdims=True);y=y-y.mean(-1,keepdims=True);return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
bb=corrs(x[ix],d5[ix])-corrs(x[ix],d2[ix]);out['student_minus_teacher_correlation']={'difference':float(corrs(x,d5)-corrs(x,d2)),'paired_service_bootstrap_95':np.quantile(bb,[.025,.975]).tolist()}
# Day-cluster bootstrap for fixed Google services and frozen model seeds. This
# addresses evaluation-day variability, not independent providers or causality.
counts={};correct={}
for mo,path,ev in [('jan',J/'january_holdout.npz',J/'predictions'),('apr',B/'prepared/google_included20/evaluation_202504.npz',E)]:
 d=read(path);y=d['y'];R=a[mo+'_r'];_,di=np.unique(d['day'],return_inverse=True);D=di.max()+1;code=(di*C+y)*2+R.astype(int);cnt=np.bincount(code,minlength=D*C*2).reshape(D,C,2);counts[mo]=cnt;correct[mo]={}
 for k in [2,5]:
  ok=np.array([read(ev/f'M{k}_s{s}_n200/predictions.npz')['predicted_label']==y for s in range(201,206)]).mean(0);correct[mo][k]=np.bincount(code,weights=ok,minlength=D*C*2).reshape(D,C,2)
G=np.array([s.startswith('google') or s=='youtube' for s in cs]);boot={k:[] for k in [2,5]}
for i in range(2000):
 idx={m:rng.integers(0,len(counts[m]),len(counts[m])) for m in counts};cnt={m:counts[m][idx[m]].sum(0) for m in counts}
 for k in boot:
  rates={m:correct[m][k][idx[m]].sum(0)/np.maximum(cnt[m],1) for m in counts};change=rates['apr'][G]-rates['jan'][G];boot[k].append((change[:,0]-change[:,1]).mean()*100)
out['day_cluster_bootstrap_NminusR_change']={f'M{k}':{'days_jan':len(counts['jan']),'days_apr':len(counts['apr']),'ci95_pp':np.quantile(v,[.025,.975]).tolist()} for k,v in boot.items()}
(P/'sensitivity.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False))
