"""Summarize all three planned matched repetitions without reselection."""
from pathlib import Path
import json,time,hashlib
import numpy as np
H=Path('/content/revision53');D=H/'matched';start=time.monotonic()
while 'MATCHED_REPEATS_DONE' not in (H/'repeats.log').read_text(errors='replace'):
    if time.monotonic()-start>6*3600:raise TimeoutError('Matched analysis wait exceeded six hours')
    time.sleep(15)
def read(p):return json.loads(p.read_text())
def f1(cm):
    den=cm.sum(-1)+cm.sum(-2);return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype='f8'),where=den>0).mean(-1)
ready=read(D/'ready.json');y=np.load(D/'test/y.npy');days,di=np.unique(np.load(D/'test/day.npy'),return_inverse=True)
known=np.unique(np.concatenate([np.load(D/n/'gh.npy') for n in ['calibration','selection']]).view('V16').ravel());keys=np.ascontiguousarray(np.load(D/'test/gh.npy')).view('V16').ravel();pos=np.searchsorted(known,keys);novel=(pos==len(known))|(known[np.minimum(pos,len(known)-1)]!=keys)
rng=np.random.default_rng(20261118);sampling=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=2000)
results={};boot={};dcms={};protocols={}
for seed in [9511,9512,9513]:
    base=D/('results' if seed==9511 else f'results_s{seed}');results[str(seed)]={};protocols[str(seed)]={}
    for arm in ['past','mixed']:
        results[str(seed)][arm]={};protocols[str(seed)][arm]={}
        for kind in ['first30','whole']:
            path=base/arm/kind;r=read(path/'result.json');p=np.load(path/'predictions.npy');pr=read(path/'protocol.json');assert len(p)==len(y) and pr['seed']==seed and pr['train_rows']==ready['train_rows']
            cm=np.bincount(y.astype('i8')*53+p,minlength=2809).reshape(53,53);assert abs(float(f1(cm))-r['evaluation']['macro_f1'])<1e-12
            new=np.bincount(y[novel].astype('i8')*53+p[novel],minlength=2809).reshape(53,53)
            results[str(seed)][arm][kind]=dict(f1=r['evaluation']['macro_f1'],accuracy=r['evaluation']['accuracy'],months={k:v['macro_f1'] for k,v in r['by_month'].items()},novel_f1=float(f1(new)),elapsed=r['elapsed'],chosen_strength=r['selected']['strength'])
            protocols[str(seed)][arm][kind]=dict(initial_state=pr['initial_state_sha256'],batch_order=r['batch_index_order_sha256'],label_order=r['class_order_sha256'],steps=pr['steps'],train_rows=pr['train_rows'])
            dc=np.bincount(di*2809+y*53+p,minlength=len(days)*2809).reshape(len(days),53,53);key=f'{seed}_{arm}_{kind}';dcms[key]=dc;boot[key]=f1(np.tensordot(sampling,dc,axes=1))
    assert protocols[str(seed)]['past']['first30']['initial_state']==protocols[str(seed)]['mixed']['first30']['initial_state']
    for kind in ['first30','whole']:
        for key in ['batch_order','label_order','steps','train_rows']:assert protocols[str(seed)]['past'][kind][key]==protocols[str(seed)]['mixed'][kind][key]
assert len({protocols[str(s)]['past']['first30']['initial_state'] for s in [9511,9512,9513]})==3
summary={a:{} for a in ['past','mixed']};contrasts={}
for kind in ['first30','whole']:
    for arm in ['past','mixed']:
        values=np.array([results[str(s)][arm][kind]['f1'] for s in [9511,9512,9513]])
        summary[arm][kind]=dict(mean=float(values.mean()),sample_std=float(values.std(ddof=1)),min=float(values.min()),max=float(values.max()),months={m:float(np.mean([results[str(s)][arm][kind]['months'][m] for s in [9511,9512,9513]])) for m in ['202503','202504','202505']})
    b=np.mean([boot[f'{s}_mixed_{kind}']-boot[f'{s}_past_{kind}'] for s in [9511,9512,9513]],axis=0)
    contrasts[kind]=dict(delta=summary['mixed'][kind]['mean']-summary['past'][kind]['mean'],ci95=np.quantile(b,[.025,.975]).tolist(),seed_deltas=[results[str(s)]['mixed'][kind]['f1']-results[str(s)]['past'][kind]['f1'] for s in [9511,9512,9513]])
out=dict(cohort=ready,seeds=results,summary=summary,contrasts=contrasts,protocol_checks=protocols,all_matched_checks_passed=True,days=len(days),bootstrap_samples=2000,interval_scope='paired collection-day resampling, mean of three fixed fitted models; not seed-population uncertainty',novel_relative_to_calibration_selection_rows=int(novel.sum()),data_source='same archived collection, retrospective, mixed arm includes other records from test months')
(H/'matched_analysis.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(H/'matched_day_confusions.npz',days=days,**dcms)
print('MATCHED_ANALYSIS_COMPLETE',summary,contrasts,flush=True)
