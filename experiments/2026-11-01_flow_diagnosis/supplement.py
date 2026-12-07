from pathlib import Path
import json,csv,sys,math
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'experiments/2026-10-30_midterm_restart'
sys.path.insert(0,str(OLD))
from models import make_model
from training import load_checkpoint
from data import load_config,digest
from analyze import COHORTS,csvout,dump

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 man=json.loads((HERE/'manifest.json').read_text());meta=np.load(HERE/'meta.npy',mmap_mode='r');feat=np.load(HERE/'features.npy',mmap_mode='r');fi=man['features'].index('first_size');rr=[];strata=[]
 for c,s in man['services'].items():
  for month in ['202501','202504','202505']:
   ii=np.flatnonzero((meta['app']==int(c))&(meta['month']==man['months'].index(month)));v=feat[ii,fi];u,n=np.unique(v,return_counts=True)
   for j in np.argsort(-n)[:10]:rr.append(dict(service=s,month=month,size_bytes=int(u[j]),count=int(n[j]),n=len(ii),fraction=float(n[j]/len(ii))))
 csvout(HERE/'first_size_frequencies.csv',rr)
 for cohort,folder in COHORTS.items():
  cs=json.loads((folder/'protocol.json').read_text())['classes']
  for month in ['202501','202504','202505']:
   d=np.load(HERE/'evaluation_joins'/f'{cohort}_{month}.npz');val=feat[d['feature_row'],fi];categories=np.where(np.isin(val,[1200,1250,1252,1230,1232]),val,-1)
   for i,s in enumerate(cs):
    for v in [-1,1200,1250,1252,1230,1232]:
     m=(d['y']==i)&(categories==v);n=int(m.sum())
     if not n:continue
     for model in [2,5]:
      r=(d['predictions'][model][:,m]==i).mean(1);strata.append(dict(cohort=cohort,service=s,month=month,model=f'M{model}',first_size=str(v)if v!=-1 else'other',n=n,recall=float(r.mean()),sd=float(r.std(ddof=1))))
 csvout(HERE/'first_size_strata.csv',strata)
 examples=json.loads((HERE/'examples.json').read_text());attrs=[];cfg=load_config()
 for cohort,folder in COHORTS.items():
  p=json.loads((folder/'protocol.json').read_text());cs=p['classes'];records=json.loads((ROOT/p['training_verification']).read_text())['records'];r=next(r for r in records if(r['model'],r['seed'])==('M5',201));cp=ROOT/r['checkpoint'];assert digest(cp)==r['checkpoint_sha256']
  model=make_model('M5',len(cs),201,cfg,load_pretrained=False);load_checkpoint(cp,model);model.eval()
  for e in examples:
   if e['cohort']!=cohort or e['month']!='202501' or e['category']!='teacher_only':continue
   ppi=torch.zeros((1,3,30));n=len(e['packets']);ppi[0,:,:n]=torch.tensor(e['packets']).T
   with torch.inference_mode():
    mask=ppi[:,1:2]!=0;x=torch.stack([torch.log1p(ppi[:,0])/math.log1p(65000),ppi[:,1],ppi[:,2]/1500],dim=1)
    for block in model.blocks:x=F.relu(block(x))*mask
    ti=cs.index(e['service']);wi=cs.index(e['M5']);w=model.head.weight[ti]-model.head.weight[wi];bias=model.head.bias[ti]-model.head.bias[wi]
    contributions=(x[0]*w[:,None]).sum(0)/n;out=model(ppi)[0];margin=out[ti]-out[wi]
    assert abs(float(contributions.sum()+bias-margin))<2e-5
    attrs.append(dict(service=e['service'],source_id=e['source_id'],wrong_label=e['M5'],packet_center_contributions=contributions[:n].tolist(),bias_difference=float(bias),true_minus_wrong_logit=float(margin),
     meaning='Exact additive final-layer decomposition of student logits. Each center term sees at most7 neighboring packets; not causal attribution to an individual packet.'))
 dump(HERE/'student_local_evidence.json',attrs)
 dump(HERE/'supplement_status.json',dict(completed=True,local_decompositions=len(attrs),first_size_strata=len(strata),source_frequency_rows=len(rr)))
 print(json.dumps(dict(done=True,decompositions=len(attrs))))
if __name__=='__main__':main()
