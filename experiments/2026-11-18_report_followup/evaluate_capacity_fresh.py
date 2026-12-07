"""R08: all three predeclared pairs, first evaluated on newly reserved patterns."""
from pathlib import Path
import time,json,sys,gc
import numpy as np
H=Path('/content/revision53');sys.path.insert(0,str(H));start=time.monotonic()
while not (H/'fresh_results/complete.json').exists():
    if time.monotonic()-start>6*3600:raise TimeoutError('R08 fresh waits exceeded six hours')
    time.sleep(15)
import torch
from core import setup
from capacity_repeat import create,logits,digest
from temporal_matched import metric,dump
setup(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
O=H/'capacity_fresh';O.mkdir(exist_ok=True);freeze=json.loads((H/'capacity/ready.json').read_text())
for p,sha in freeze['files_sha256'].items():assert digest(H/p)==sha
assert freeze['frozen_before_fresh_predictions']
d={k:np.load(H/'fresh'/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','day']};y=np.asarray(d['y']);days,di=np.unique(d['day'],return_inverse=True);results={};cms={}
dump(O/'frozen_before_prediction.json',dict(freeze=freeze,rows=len(y),fresh_ready_sha256=digest(H/'fresh/ready.json'),gpu=torch.cuda.get_device_name(0)))
for seed in freeze['seeds']:
    results[str(seed)]={}
    for mode in ['capacity','joint']:
        print('CAPACITY_FRESH_START',seed,mode,flush=True);m,p,t,b=create(seed,control=mode=='capacity');z=logits(m,p,t,d);pred=(z+b).argmax(1).astype('i2');np.save(O/f'{seed}_{mode}.npy',pred);results[str(seed)][mode]=metric(y,pred);cms[f'{seed}_{mode}']=np.bincount(di*2809+y*53+pred,minlength=len(days)*2809).reshape(len(days),53,53)
        print('CAPACITY_FRESH_RESULT',seed,mode,results[str(seed)][mode]['macro_f1'],flush=True);del m,p,t,z,pred;gc.collect();torch.cuda.empty_cache()
sampling=np.random.default_rng(20261118).multinomial(len(days),np.full(len(days),1/len(days)),size=2000).astype('f8')
def f1(cm):
    den=cm.sum(-1)+cm.sum(-2);return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype='f8'),where=den>0).mean(-1)
intervals={};boots=[];deltas=[]
for seed in freeze['seeds']:
    a=f1(np.tensordot(sampling,cms[f'{seed}_joint'].astype('f8'),axes=1));b=f1(np.tensordot(sampling,cms[f'{seed}_capacity'].astype('f8'),axes=1));delta=results[str(seed)]['joint']['macro_f1']-results[str(seed)]['capacity']['macro_f1'];deltas.append(delta);boots.append(a-b);intervals[str(seed)]=dict(delta=delta,ci95=np.quantile(a-b,[.025,.975]).tolist())
summary={mode:dict(mean=float(np.mean([r[mode]['macro_f1'] for r in results.values()])),std=float(np.std([r[mode]['macro_f1'] for r in results.values()],ddof=1))) for mode in ['capacity','joint']}
paired=dict(delta=float(np.mean(deltas)),ci95=np.quantile(np.mean(boots,axis=0),[.025,.975]).tolist(),seed_deltas=deltas)
dump(O/'complete.json',dict(rows=len(y),seeds=results,summary=summary,paired=paired,per_seed_intervals=intervals,days=len(days),bootstrap_samples=2000,interval_scope='same collection-day draws, mean of three fixed pairs; excludes uncertainty over all seeds',frozen_model_sha256=digest(H/'capacity/ready.json'),all_three_seeds_reported=True,elapsed=time.monotonic()-start));np.savez_compressed(O/'day_confusions.npz',days=days,**cms);print('CAPACITY_FRESH_COMPLETE',summary,paired,flush=True)
