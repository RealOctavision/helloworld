"""Independent audit of stored flow-type claims. Read-only sources; no training.
Run with research/2026-09-22_plan_support/data/.venv/bin/python.
R=0-RTT observed in first 30 datagrams; N=no such observation (not full TLS).
"""
from pathlib import Path
import numpy as np, tables, json, hashlib, time
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent; OLD=OUT.parent
BASE=ROOT/'experiments/2026-10-30_midterm_restart'; P=BASE/'prepared/google_included20'
JD=ROOT/'experiments/2026-10-31_same_month_evaluation/google_included20'
EV=BASE/'main_recovered/evaluation_083e2ab53fa66d6f/extracted/main_evaluation/202504'
cfg=json.loads((BASE/'config.json').read_text()); classes=cfg['cohorts']['google_included20']['classes']; codes=np.array(cfg['cohorts']['google_included20']['codes']); C=len(classes)
G=np.array([s.startswith('google') or s=='youtube' for s in classes]); rng=np.random.default_rng(20261114)
def read(p):
 with np.load(p) as z: return dict(z)
def dump(name,d):
 (OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def canon(x):
 x=x.copy();x[:,0]=np.clip(x[:,0],0,65000);x[:,2]=np.clip(x[:,2],1,1500);x*= (x[:,1]!=0)[:,None,:];return x
def types(q,d):
 r=((q&2)!=0).any(1);f=(~r)&((q[:,0]&1)!=0)&((q&4)!=0).any(1)
 fc=(~r)&((q[:,0]&1)!=0)&(((q&4)!=0)&(d==1)).any(1)
 return r,f,fc
sets={'jan':read(JD/'january_holdout.npz'),'apr':read(P/'evaluation_202504.npz')}
for s in range(201,206):
 d=read(P/f'main_seed{s}.npz');m=d['rank']<200;sets[str(s)]={k:v[m] for k,v in d.items()}
allids=np.unique(np.concatenate([d['id'] for d in sets.values()])); n=len(allids)
qp=np.zeros((n,30),np.int16);zr=np.zeros(n,np.uint16);seen=np.zeros(n,np.uint8);ys=np.zeros(n,np.int16);xx=np.zeros((n,3,30),np.int32)
vers=np.zeros(n,np.uint32);mult=np.zeros(n,np.uint8)
monthly={};source=ROOT/cfg['source'];t0=time.time()
with tables.open_file(source,'r') as h:
 for nd in sorted(h.root.flows._f_iter_nodes(),key=lambda t:t.name):
  mo=nd.name[1:7]; a=nd.read(); app=a['APP']; z=a['QUIC_ZERO_RTT']>0;r=((a['QUIC_PACKETS']&2)!=0).any(1)
  cnt=monthly.setdefault(mo,np.zeros((C,3),np.int64))
  for c,code in enumerate(codes):
   m=app==code;cnt[c]+=[m.sum(),(m&z).sum(),(m&r).sum()]
  if mo not in ('202501','202504'): continue
  pos=np.searchsorted(allids,a['ID']);hit=(pos<n)&(allids[np.minimum(pos,n-1)]==a['ID']);ii=pos[hit]
  qp[ii]=a['QUIC_PACKETS'][hit];zr[ii]=a['QUIC_ZERO_RTT'][hit];seen[ii]+=1;ys[ii]=a['APP'][hit];xx[ii]=canon(a['PPI'][hit]);vers[ii]=a['QUIC_VERSION'][hit];mult[ii]=a['QUIC_MULTIPLEXED'][hit]
assert (seen==1).all(),np.unique(seen,return_counts=True)
print('Source scan complete',round(time.time()-t0,1),flush=True)
original=read(OLD/'types.npz');checks={}; attached={}
for key,d in sets.items():
 ix=np.searchsorted(allids,d['id']);assert np.array_equal(ys[ix],codes[d['y']]);assert np.array_equal(xx[ix],d['X']);assert len(np.unique(d['id']))==len(d['id'])
 d.update(qp=qp[ix],zr=zr[ix],version=vers[ix],multiplexed=mult[ix]);d['r'],d['f'],d['fc']=types(d['qp'],d['X'][:,1])
 if key=='apr': assert np.array_equal(d['qp'],original['eval_qp']) and np.array_equal(d['zr'],original['eval_zr']) and np.array_equal(d['y'],original['eval_y']) and np.array_equal(d['id'],original['eval_id'])
 elif key not in ('jan','apr'): assert np.array_equal(d['qp'],original[f'tr{key}_qp']) and np.array_equal(d['zr'],original[f'tr{key}_zr']) and np.array_equal(d['y'],original[f'tr{key}_y'])
 checks[key]={'n':len(d['id']),'r_share':float(d['r'].mean()),'f_share':float(d['f'].mean()),'u_share':float((~(d['r']|d['f'])).mean()),'r_zr_disagree':int((d['r']!=(d['zr']>0)).sum()),'F_without_client_handshake':int((d['f']&~d['fc']).sum()),'invalid_padding_flags':int(((d['qp']!=0)&(d['X'][:,1]==0)).sum()),'multiplexed_flows':int((d['multiplexed']>0).sum()),'source_id_label_canonical_ppi_match':True}
 attached.update({key+'_'+k:d[k] for k in ('qp','zr','r','f','fc','version','multiplexed')})
np.savez_compressed(OUT/'attached.npz',**attached)
dump('integrity.json',checks);dump('monthly.json',{'classes':classes,'columns':['count','zero_rtt_entire_flow','zero_rtt_first30'],'months':{k:v.tolist() for k,v in monthly.items()}})
# PPI equality and disjointness: preserve natural evaluation then sensitivity.
def pkeys(x): return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
ref=np.unique(np.concatenate([pkeys(sets[str(s)]['X']) for s in range(201,206)]));refids=np.unique(np.concatenate([sets[str(s)]['id'] for s in range(201,206)]))
for month in ('jan','apr'):
 d=sets[month];keys=pkeys(d['X']);p=np.searchsorted(ref,keys);over=(p<len(ref))&(ref[np.minimum(p,len(ref)-1)]==keys)
 _,first,inv,count=np.unique(keys,return_index=True,return_inverse=True,return_counts=True);lo=np.full(len(first),C);hi=np.full(len(first),-1);np.minimum.at(lo,inv,d['y']);np.maximum.at(hi,inv,d['y']);bad=lo!=hi
 clean=np.zeros(len(keys),bool);clean[first[~bad]]=True;clean&=~over;d['clean']=clean
 checks[month].update(train_id_overlap=int(np.isin(d['id'],refids).sum()),train_ppi_overlap=int(over.sum()),unique_input_groups=len(first),conflicting_input_rows=int(bad[inv].sum()),clean_n=int(clean.sum()))
 d['pred']=[]
 for model in range(6):
  arr=[]
  for seed in range(201,206):
   path=(JD/'predictions' if month=='jan' else EV)/f'M{model}_s{seed}_n200/predictions.npz';z=read(path)
   assert np.array_equal(z['id'],d['id']);assert np.array_equal(z['y'],d['y']);assert ((z['predicted_label']>=0)&(z['predicted_label']<C)).all();arr.append(z['predicted_label'])
  d['pred'].append(np.array(arr))
 d['pred']=np.array(d['pred']);d['ok']=d['pred']==d['y'][None,None,:]
dump('integrity.json',checks)
tr=np.array([[sets[str(s)]['r'][sets[str(s)]['y']==c].mean() for c in range(C)] for s in range(201,206)]);tm=tr.mean(0)
def rec(d,mask):
 v=np.full((6,5,C),np.nan)
 for c in range(C):
  m=(d['y']==c)&mask
  if m.any():v[:,:,c]=d['ok'][:,:,m].mean(2)
 return v
summary={};recs={}
for month in ('jan','apr'):
 d=sets[month];summary[month]={};recs[month]={}
 for name,mask in [('R',d['r']),('N',~d['r']),('F',d['f']),('FC',d['fc']),('U',~(d['r']|d['f'])),('cleanR',d['r']&d['clean']),('cleanN',~d['r']&d['clean']),('all',np.ones(len(d['y']),bool))]:
  rr=rec(d,mask);recs[month][name]=rr;nn=np.bincount(d['y'][mask],minlength=C)
  summary[month][name]={'support':nn.tolist(),'recall':{f'M{k}':np.where(np.isnan(rr[k]),-1,rr[k]).tolist() for k in range(6)}}
dump('recalls.json',{'classes':classes,'train_R_share_per_seed':tr.tolist(),'results':summary})
# Correlations across services, not flows; bootstrap services to show sensitivity.
def corr_summary(x,y):
 ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok];r=float(np.corrcoef(x,y)[0,1]);ix=rng.integers(0,len(x),(10000,len(x)))
 xb=x[ix];yb=y[ix];xb-=xb.mean(1)[:,None];yb-=yb.mean(1)[:,None];boot=(xb*yb).sum(1)/np.sqrt((xb*xb).sum(1)*(yb*yb).sum(1));ci=np.nanquantile(boot,[.025,.975])
 return {'n_services':len(x),'pearson':r,'service_bootstrap_95':ci.tolist(),'leave_one_service_out_range':[float(min(np.corrcoef(np.delete(x,j),np.delete(y,j))[0,1] for j in range(len(x)))),float(max(np.corrcoef(np.delete(x,j),np.delete(y,j))[0,1] for j in range(len(x))))]}
correlations={}
for month in ('jan','apr'):
 for other in ('F','N','cleanN'):
  rname='cleanR' if other=='cleanN' else 'R';rr=recs[month][rname];ff=recs[month][other];nr=np.array(summary[month][rname]['support']);nf=np.array(summary[month][other]['support']);eligible=(nr>=30)&(nf>=30)
  for model in range(6):
   diff=(rr[model]-ff[model]).mean(0)
   for group,gg in [('all',np.ones(C,bool)),('google',G)]:
    m=eligible&gg;v=corr_summary(tm[m],diff[m]);v['per_seed']=[float(np.corrcoef(tr[s,m],(rr[model,s]-ff[model,s])[m])[0,1]) for s in range(5)];correlations[f'{month}_{rname}-{other}_M{model}_{group}']=v
dump('correlations.json',correlations)
# Teacher-student gap: additive decomposition of macro recall, not macro F1.
gaps={}
for month in ('jan','apr'):
 d=sets[month];minor=np.where(tm[d['y']]>=.5,~d['r'],d['r']);delta=d['ok'][2].mean(0)-d['ok'][5].mean(0);yy=d['y'];weights=1/np.bincount(yy)[yy]/C
 total=float(np.sum(weights*delta));part=float(np.sum(weights[minor]*delta[minor]));gaps[month]={'macro_recall_gap':total,'minority_contribution':part,'majority_contribution':total-part,'minority_fraction_of_gap':part/total,'minority_fraction_class_balanced':float(weights[minor].sum()),'minority_fraction_natural':float(minor.mean()),'micro_accuracy_gap':float(delta.mean()),'micro_minority_contribution':float((delta*minor).mean()),'micro_minority_fraction_of_gap':float((delta*minor).sum()/delta.sum())}
 # Original 18-service unweighted conditional recall, plus actually claimed 0.1-0.9 filter.
 support=np.minimum(summary[month]['R']['support'],summary[month]['N']['support']);eligible=support>=20
 for label,mask in [('supported',eligible),('train_10_to_90_percent',eligible&(tm>=.1)&(tm<=.9))]:
  vals={}
  for model in (2,3,5):
   rr=recs[month]['R'][model].mean(0);ff=recs[month]['N'][model].mean(0);mi=np.where(tm>=.5,ff,rr);ma=np.where(tm>=.5,rr,ff);vals[f'M{model}']={'minority':float(mi[mask].mean()),'majority':float(ma[mask].mean())}
  gaps[month][label]={'n':int(mask.sum()),'models':vals}
dump('gap_decomposition.json',gaps)
# Consistent first30 type definition Jan-April Google service-average recall change.
drift={}
for model in range(6):
 for other in ('N','F','FC','cleanN'):
  rname='cleanR' if other=='cleanN' else 'R';elig=G.copy()
  for mo in ('jan','apr'):
   elig&=np.array(summary[mo][rname]['support'])>=20;elig&=np.array(summary[mo][other]['support'])>=20
  dr=(recs['apr'][rname][model]-recs['jan'][rname][model]).mean(0)[elig];dn=(recs['apr'][other][model]-recs['jan'][other][model]).mean(0)[elig];ix=rng.integers(0,len(dr),(10000,len(dr)))
  drift[f'M{model}_{rname}-{other}']={'n':int(elig.sum()),'R_change_pp':float(dr.mean()*100),'other_change_pp':float(dn.mean()*100),'difference_pp':float((dn-dr).mean()*100),'difference_service_bootstrap_95_pp':np.quantile((dn-dr)[ix].mean(1)*100,[.025,.975]).tolist(),'R_service_changes_pp':(dr*100).tolist(),'other_service_changes_pp':(dn*100).tolist(),'services':np.array(classes)[elig].tolist()}
dump('drift.json',drift)
# Original weighted macro F1 reproduction; decompose type shift in additive balanced recall.
def macrof1(y,p,w):
 cm=np.bincount(y*C+p,weights=w,minlength=C*C).reshape(C,C);den=cm.sum(0)+cm.sum(1);return float(np.divide(2*np.diag(cm),den,out=np.zeros(C),where=den>0).mean())
d=sets['apr'];w=np.ones(len(d['y']));pr=np.array([d['r'][d['y']==c].mean() for c in range(C)])
for c in range(C):
 if 0<pr[c]<1:
  m=d['y']==c;w[m&d['r']]=tm[c]/pr[c];w[m&~d['r']]=(1-tm[c])/(1-pr[c])
rw={}
for model in range(6):
 raw=[macrof1(d['y'],p,np.ones(len(w))) for p in d['pred'][model]];new=[macrof1(d['y'],p,w) for p in d['pred'][model]]
 rw[f'M{model}']={'raw':raw,'reweighted':new,'delta_pp':float((np.mean(new)-np.mean(raw))*100)}
dump('reweight.json',rw)
print('DONE',json.dumps({'integrity':checks,'gap':gaps,'reweight':rw},ensure_ascii=False),flush=True)
