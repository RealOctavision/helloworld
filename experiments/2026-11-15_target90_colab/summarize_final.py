"""Offline reporting from frozen-model predictions; never modifies models."""
from pathlib import Path
import numpy as np,json,csv
r=Path(__file__).resolve().parent;frozen=json.loads((r/'frozen_final.json').read_text());classes=json.loads((r/'data/manifest.json').read_text())['classes'];C=len(classes)
rows=[];services=[];months=[];changes=[];google=[];uncertainty=[];confusions=[];observation=[]

def score(cm):
 tp=np.diagonal(cm,axis1=-2,axis2=-1);support=cm.sum(-1);pred=cm.sum(-2)
 return np.divide(2*tp,support+pred,out=np.zeros_like(tp,dtype='f8'),where=(support+pred)>0)

def daycms(y,p,day):
 _,d=np.unique(day,return_inverse=True);n=d.max()+1
 return np.bincount(d.astype('i8')*C*C+y.astype('i8')*C+p,minlength=n*C*C).reshape(n,C,C)

for cohort in frozen['cohorts']:
 data=r/cohort;y=np.load(data/'y.npy');day=np.load(data/'day.npy');cmcache={};metrics={}
 for rec in frozen['candidates']:
  tag=rec['tag'];out=r/'final_test'/cohort/tag
  if not (out/'evaluation.json').exists():raise RuntimeError(f'missing frozen result {cohort}/{tag}')
  met=json.loads((out/'metrics.json').read_text());m=met['overall'];metrics[tag]=m
  raw=json.loads((out/'raw_metrics.json').read_text())
  rows.append(dict(cohort=cohort,model=tag,observation=rec['scope'],arm=rec['arm'],rows=m['rows'],macro_f1_pct=100*m['macro_f1'],accuracy_pct=100*m['accuracy'],raw_macro_f1_pct=100*raw['macro_f1'],calibration_gain_pp=100*(m['macro_f1']-raw['macro_f1']),target90_reached=m['macro_f1']>=.9))
  for j,s in enumerate(classes):services.append(dict(cohort=cohort,model=tag,service=s,support=m['support'][j],precision_pct=100*m['precision'][j],recall_pct=100*m['recall'][j],f1_pct=100*m['f1'][j]))
  for month,mm in met['by_month'].items():months.append(dict(cohort=cohort,model=tag,month=month,rows=mm['rows'],supported_classes=sum(n>0 for n in mm['support']),fixed53_macro_f1_pct=100*mm['macro_f1'],supported_macro_f1_pct=100*mm['supported_macro_f1'],accuracy_pct=100*mm['accuracy']))
  for group,gm in json.loads((out/'observation_groups.json').read_text()).items():observation.append(dict(cohort=cohort,model=tag,group=group,rows=gm['rows'],supported_classes=sum(n>0 for n in gm['support']),fixed53_macro_f1_pct=100*gm['macro_f1'],supported_macro_f1_pct=100*gm['supported_macro_f1'],accuracy_pct=100*gm['accuracy']))
  cm=np.array(m['confusion']);g=[i for i,c in enumerate(classes) if c.startswith('google-') or c in ['youtube','firebase-crashlytics','chrome-remotedesktop']]
  google.append(dict(cohort=cohort,model=tag,google_labels=len(g),macro_f1_in53_pct=float(100*np.array(m['f1'])[g].mean()),google_true_rows=int(cm[g].sum()),google_true_accuracy_pct=float(100*cm.diagonal()[g].sum()/cm[g].sum()),note='true Google-family subset; predictions still choose among all53, not an oracle closed-set classifier'))
  if tag.startswith(('first30_','whole_flow_','reference_ensemble_')):
   pred=np.load(out/'predictions.npy');cmcache[tag]=daycms(y,pred,day)
   for j in np.argsort(m['f1'])[:12]:
    top=cm[j].copy();top[j]=0
    for k in np.argsort(top)[-3:][::-1]:
     if top[k]>0:confusions.append(dict(cohort=cohort,model=tag,true_service=classes[j],predicted_service=classes[k],count=int(top[k]),true_support=m['support'][j],true_fraction_pct=100*top[k]/max(1,m['support'][j])))
 for arm in ['no_ipt','with_ipt']:
  base=f'reference_ensemble_{arm}'
  for scope in ['first30','whole_flow']:
   tag=f'{scope}_{arm}'
   for j,s in enumerate(classes):changes.append(dict(cohort=cohort,arm=arm,observation=scope,service=s,support=metrics[tag]['support'][j],baseline_f1_pct=100*metrics[base]['f1'][j],new_f1_pct=100*metrics[tag]['f1'][j],delta_pp=100*(metrics[tag]['f1'][j]-metrics[base]['f1'][j])))
   # Day block bootstrap conditional on this already-trained fixed model.
   ac=cmcache[tag];bc=cmcache[base];assert len(ac)==len(bc)
   rng=np.random.default_rng(15112026);w=rng.multinomial(len(ac),np.full(len(ac),1/len(ac)),size=1000).astype('f8')
   aa=(w@ac.reshape(len(ac),-1).astype('f8')).reshape(-1,C,C);bb=(w@bc.reshape(len(bc),-1).astype('f8')).reshape(-1,C,C)
   delta=100*(score(aa).mean(1)-score(bb).mean(1));ci=np.quantile(delta,[.025,.975])
   uncertainty.append(dict(cohort=cohort,model=tag,baseline=base,delta_pp=100*(metrics[tag]['macro_f1']-metrics[base]['macro_f1']),day_block_bootstrap95_low_pp=float(ci[0]),day_block_bootstrap95_high_pp=float(ci[1]),days=len(ac),replicates=1000,note='paired day bootstrap, fixed trained models; does not include seed uncertainty'))
 for effect,a,b in [('time_first30','first30_no_ipt','first30_with_ipt'),('time_whole_flow','whole_flow_no_ipt','whole_flow_with_ipt')]:
  # Models separately selected per arm; not a pure timing ablation if architectures differ.
  uncertainty.append(dict(cohort=cohort,model=b,baseline=a,delta_pp=100*(metrics[b]['macro_f1']-metrics[a]['macro_f1']),note='independently selected arm comparison; consult matched selection controls for timing ablation'))
for name,rr in [('final_overview',rows),('final_services',services),('final_months',months),('fine_service_changes',changes),('google_family_results',google),('fine_service_confusions',confusions),('observation_budget_results',observation)]:
 with (r/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(r/'final_uncertainty.json').write_text(json.dumps(uncertainty,indent=2)+'\n')
print(json.dumps(rows,indent=2));print('BOOTSTRAP',json.dumps(uncertainty))
