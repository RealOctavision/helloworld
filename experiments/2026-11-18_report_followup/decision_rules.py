"""R01-R03, settings selected before opening the historical confirmation scores."""
from pathlib import Path
import json,time,hashlib,gc,argparse
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax,logsumexp
H=Path(__file__).resolve().parent;OLD=H.parent/'2026-11-15_weak8_colab';C=53

def dump(name,obj):
 p=H/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)
def load(split):
 d=H/'scores'/split
 assert (d/'complete.json').exists(),f'Scores incomplete: {split}'
 return {p.stem:np.load(p,mmap_mode='r') for p in d.glob('*.npy')}
def metric(y,p):
 cm=np.bincount(np.asarray(y,dtype='i8')*C+p,minlength=C*C).reshape(C,C);den=cm.sum(0)+cm.sum(1)
 return dict(macro_f1=float(np.divide(2*cm.diagonal(),den,out=np.zeros(C),where=den>0).mean()),accuracy=float(np.trace(cm)/cm.sum()),rows=len(y))
def f1(y,p):return metric(y,p)['macro_f1']
def frozen_scores(d):
 manifest=json.loads((OLD/'model_bundle/manifest.json').read_text());out=[]
 for track,z in [('first30_no_ipt',d['initial']),('whole_flow_with_ipt',.75*d['neural']+.25*d['tree'])]:
  b=json.loads((OLD/'model_bundle'/manifest['models'][track]['bias_file']).read_text());out.append(z+np.asarray(b['bias'])[np.searchsorted(b['length_boundaries'],d['length'])])
 return out

def temperature(z,y,offset=None):
 off=0 if offset is None else offset
 def nll(logt):
  s=z/np.exp(logt)+off
  return float((logsumexp(s,axis=1)-s[np.arange(len(y)),y]).mean())
 r=minimize_scalar(nll,bounds=(np.log(.25),np.log(8)),method='bounded',options={'xatol':1e-4})
 return float(np.exp(r.x))
def margins(z):
 v=np.partition(z,-2,axis=1)[:,-2:]
 return v[:,-1]-v[:,-2]

def transition(y,e,p):
 ce=e==y;cp=p==y
 return dict(**metric(y,p),wrong_to_right=int((~ce&cp).sum()),right_to_wrong=int((ce&~cp).sum()),changed=int((e!=p).sum()))

def fit_bias(z,y,start,order):
 # Same grids, float32 arithmetic and tie rule as the retained implementation.
 b=np.asarray(start,dtype='f4').copy();scores=z.astype('f4')+b;trace=[]
 for grid in [[-1.,-.5,0.,.5,1.],[-.5,-.25,0.,.25,.5],[-.25,0.,.25]]:
  for c in order:
   col=scores[:,c].copy();scores[:,c]=-np.inf;other=scores.argmax(1);value=scores[np.arange(len(y)),other];scores[:,c]=col
   options=[(f1(y,np.where(col+v>value,c,other)),v) for v in grid]
   score,v=max(options,key=lambda r:(r[0],-abs(r[1])));b[c]+=v;scores[:,c]+=v
  trace.append(f1(y,scores.argmax(1)))
 return b,trace

def prior_bias(z,y,direction):
 rows=[dict(alpha=a,f1=f1(y,(z+a*direction).argmax(1))) for a in [0,.25,.5,.75,1,1.5,2]]
 best=max(rows,key=lambda r:(r['f1'],-r['alpha']));return best['alpha']*direction,rows

def setup_priors(cal):
 pop=np.asarray(json.loads((OLD/'augmentation_manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum()
 q=np.sqrt(pop);q/=q.sum();pi=np.bincount(cal['y'],minlength=C).astype('f8');pi/=pi.sum()
 return dict(neural_sample=q.tolist(),tree_sample=np.full(C,1/C).tolist(),target=pi.tolist())
def combine(d,family,w,temps,priors):
 n=np.asarray(d['neural']);t=np.asarray(d['tree']);pi=np.array(priors['target']);qn=np.array(priors['neural_sample']);qt=np.array(priors['tree_sample'])
 if family=='probability':
  pn=softmax(n/temps['neural']+np.log(pi)-np.log(qn),axis=1);pt=softmax(t/temps['tree']+np.log(pi)-np.log(qt),axis=1)
  return np.log(np.maximum((1-w)*pn+w*pt,1e-30)),np.zeros(C)
 if family=='temperature':n=n/temps['neural'];t=t/temps['tree']
 return (1-w)*n+w*t,np.log(pi)-((1-w)*np.log(qn)+w*np.log(qt))

def fit_all():
 cal=load('calibration');val=load('selection');cy=np.array(cal['y']);vy=np.array(val['y']);start=time.monotonic()
 if not (H/'update_frozen.json').exists():
  ce,cf=frozen_scores(cal);ve,vf=frozen_scores(val);te=temperature(ce,cy);tf=temperature(cf,cy)
  em=margins(ve)/te;fm=margins(vf)/tf;ep=ve.argmax(1);fp=vf.argmax(1);rows=[]
  for delta in [-8,-4,-2,-1,-.5,0,.5,1,2,4,8]:
   for threshold in [0,.5,1,2]:
    choose=(fm-em>=delta)&(fm>=threshold);p=np.where(choose,fp,ep)
    rows.append(dict(delta=delta,min_final_margin=threshold,**transition(vy,ep,p)))
  # Always update is an explicit candidate; keep it when no gate improves selection F1.
  baseline=transition(vy,ep,fp);best=max(rows,key=lambda r:(r['macro_f1'],-r['right_to_wrong'],-r['changed']))
  chosen={'kind':'margin',**best} if best['macro_f1']>baseline['macro_f1'] else {'kind':'always',**baseline}
  # Fixed second objective: among rules losing <=0.1 pp validation F1, choose fewest harmful updates.
  eligible=[r for r in rows if r['macro_f1']>=baseline['macro_f1']-.001]
  cautious={'kind':'margin',**min(eligible,key=lambda r:(r['right_to_wrong'],-r['macro_f1']))} if eligible else {'kind':'always',**baseline}
  dump('update_frozen.json',dict(temperature_initial=te,temperature_final=tf,validation_rows=len(vy),baseline=baseline,candidates=rows,selected=chosen,cautious=cautious,cautious_max_selection_f1_loss_pp=.1,test_opened=False,scope='thresholds selected on historical M selection probe; no new classifier trained'))
  print('R01_FROZEN',chosen,cautious,flush=True);del ce,cf,ve,vf;gc.collect()
 priors=setup_priors(cal);order=np.argsort(-np.bincount(cy,minlength=C))
 if not (H/'fusion_frozen.json').exists():
  temps={k:temperature(np.asarray(cal[k]),cy,np.log(priors['target'])-np.log(priors[k+'_sample'])) for k in ['neural','tree']}
  rows=[]
  # Fixed grid chosen before checking any confirmation result.
  for family in ['raw','temperature','probability']:
   for w in [0,.25,.5,.75,1]:
    z,direction=combine(cal,family,w,temps,priors);vz,_=combine(val,family,w,temps,priors)
    b0,grid=prior_bias(z,cy,direction);bb,trace=fit_bias(z,cy,b0,order);opts=[]
    for strength in [0,.5,1]:
     b=b0+strength*(bb-b0);opts.append(dict(strength=strength,bias=b.tolist(),macro_f1=f1(vy,(vz+b).argmax(1))))
    best=max(opts,key=lambda r:(r['macro_f1'],-r['strength']))
    row=dict(family=family,tree_weight=w,selected=best,options=opts,prior_grid=grid,fit_trace=trace)
    rows.append(row);dump('fusion_progress.json',dict(temperatures=temps,priors=priors,rows=rows));print('R02_FIT',family,w,best['macro_f1'],round(time.monotonic()-start,1),flush=True)
  selected={fam:max([r for r in rows if r['family']==fam],key=lambda r:(r['selected']['macro_f1'],-abs(r['tree_weight']-.25))) for fam in ['raw','temperature','probability']}
  overall=max(selected.values(),key=lambda r:r['selected']['macro_f1'])
  dump('fusion_frozen.json',dict(temperatures=temps,priors=priors,candidates=rows,selected_by_family=selected,selected_overall=overall,test_opened=False,calibration_rows=len(cy),selection_rows=len(vy),fixed_grid=True))
 if not (H/'order_frozen.json').exists():
  z=.75*cal['neural']+.25*cal['tree'];vz=.75*val['neural']+.25*val['tree'];direction=np.log(priors['target'])-(.75*np.log(priors['neural_sample'])+.25*np.log(priors['tree_sample']));b0,grid=prior_bias(z,cy,direction)
  orders={'frequent_first':order,'rare_first':order[::-1],**{f'random_{s}':np.random.default_rng(s).permutation(C) for s in [1801,1802,1803]}};rows=[]
  for name,permutation in orders.items():
   bb,trace=fit_bias(z,cy,b0,permutation);options=[]
   for strength in [0,.5,1]:
    b=b0+strength*(bb-b0);options.append(dict(strength=strength,bias=b.tolist(),macro_f1=f1(vy,(vz+b).argmax(1))))
   best=max(options,key=lambda r:(r['macro_f1'],-r['strength']));rows.append(dict(order=name,permutation=permutation.tolist(),selected=best,fit_trace=trace,options=options));print('R03_FIT',name,best['macro_f1'],flush=True)
  dump('order_frozen.json',dict(start_bias=b0.tolist(),prior_grid=grid,candidates=rows,test_opened=False,note='All orders reported. Do not select an order using confirmation. Same three coordinate sweeps.'))
 print('RULE_FITTING_DONE',round(time.monotonic()-start,1),flush=True)

def apply_update(d,policy,config):
 e,f=frozen_scores(d);ep=e.argmax(1);fp=f.argmax(1)
 if policy['kind']=='always':return fp
 em=margins(e)/config['temperature_initial'];fm=margins(f)/config['temperature_final'];return np.where((fm-em>=policy['delta'])&(fm>=policy['min_final_margin']),fp,ep)

def evaluate():
 assert all((H/n).exists() for n in ['update_frozen.json','fusion_frozen.json','order_frozen.json'])
 d=load('confirmation');y=np.asarray(d['y']);e,f=frozen_scores(d);ep=e.argmax(1);fp=f.argmax(1)
 out=H/'decision_predictions';out.mkdir(exist_ok=True);r={};cfg=json.loads((H/'update_frozen.json').read_text())
 for name,p in [('initial',ep),('always',fp),('selected',apply_update(d,cfg['selected'],cfg)),('cautious',apply_update(d,cfg['cautious'],cfg))]:
  r[name]=transition(y,ep,p);np.save(out/f'update_{name}.npy',p.astype('i2'))
 dump('update_results.json',dict(cohort='historical M novel-pattern confirmation',rows=len(y),policies=r,frozen_sha256=hashlib.sha256((H/'update_frozen.json').read_bytes()).hexdigest()))
 print('R01_RESULT',r,flush=True);del e,f;gc.collect()
 cfg=json.loads((H/'fusion_frozen.json').read_text());rows=[]
 # Report every preregistered family/weight with its validation-chosen bias strength.
 for row in cfg['candidates']:
  z,_=combine(d,row['family'],row['tree_weight'],cfg['temperatures'],cfg['priors']);pred=(z+np.asarray(row['selected']['bias'])).argmax(1)
  result=dict(family=row['family'],tree_weight=row['tree_weight'],**metric(y,pred));rows.append(result)
  selected=cfg['selected_by_family'][row['family']]
  if row['tree_weight']==selected['tree_weight']:np.save(out/f'fusion_{row["family"]}.npy',pred.astype('i2'))
  print('R02_RESULT',result,flush=True);del z;gc.collect()
 dump('fusion_results.json',dict(cohort='historical M novel-pattern confirmation',rows=len(y),candidates=rows,frozen_sha256=hashlib.sha256((H/'fusion_frozen.json').read_bytes()).hexdigest()))
 cfg=json.loads((H/'order_frozen.json').read_text());z=.75*d['neural']+.25*d['tree'];rows=[]
 for row in cfg['candidates']:
  p=(z+np.asarray(row['selected']['bias'])).argmax(1);rows.append(dict(order=row['order'],strength=row['selected']['strength'],**metric(y,p)));np.save(out/f'order_{row["order"]}.npy',p.astype('i2'))
 dump('order_results.json',dict(cohort='historical M novel-pattern confirmation',rows=len(y),candidates=rows,frozen_sha256=hashlib.sha256((H/'order_frozen.json').read_bytes()).hexdigest()))
 print('R03_RESULT',rows,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','evaluate']);a=p.parse_args()
 fit_all() if a.phase=='fit' else evaluate()
