"""Independent E1b past counts, selection, cached-only metrics and original parity."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1];E1=HERE/'calibration';AUDIT=ROOT/'experiments/2026-10-28_data_audit'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p,fields=None):
 with np.load(p,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
p=read(OUT/'protocol.json');prior=read(OUT/'prior_counts.json');sel=read(OUT/'selection.json');s=read(OUT/'summary.json');assert p['code_sha256']==sha(HERE/'prior_source_probe.py')and sel['prior_counts_sha256']==sha(OUT/'prior_counts.json')
for field,file in [('original_e1_protocol_sha256','protocol.json'),('original_e1_selection_sha256','selection.json'),('original_e1_data_contract_sha256','data_contract.json'),('original_e1_guard_amendment_sha256','guard_amendment.json')]:assert p[field]==sha(E1/file)
assert sha(AUDIT/'meta.npy')==prior['source_meta_sha256'];meta=np.load(AUDIT/'meta.npy',mmap_mode='r');past=load(OUT/'past_source_rows.npz');assert len(np.unique(past['audit_cache_row']))==len(past['audit_cache_row']);mm=meta[past['audit_cache_row']];assert np.all(past['stored_time_last']<p['prior']['cutoff_unix'])and np.all(np.isin(mm['day']//100,[202501,202502,202503]))
cfg=read(ROOT/'experiments/2026-10-30_midterm_restart/config.json')['cohorts']['google_only20'];codes=cfg['codes'];assert cfg['classes']==p['classes'];lut=np.full(256,-1,dtype='i8');lut[codes]=np.arange(20);y=lut[mm['app']];assert np.all(y>=0);counts=np.bincount(y,minlength=20);assert counts.tolist()==prior['counts']and len(y)==prior['n'];expected=(counts+.5)/(len(y)+10);assert np.array_equal(expected,np.asarray(prior['smoothed_prior']))
native=read(OUT/'native_verification.json');assert native['prior_counts_sha256']==sha(OUT/'prior_counts.json') and native['source_meta_sha256']==prior['source_meta_sha256'];nativechecks=native['native_boundary_day_checks']
front=list(csv.DictReader((OUT/'tune_frontier.csv').open()));choices={c['job']:c for c in sel['choices']}
for job in p['jobs']:
 candidates=[r for r in front if r['job']==job['id']and r['feasible']=='True'];best=max(candidates,key=lambda r:(float(r['natural_macro_f1']),float(r['accuracy']),-float(r['lambda_value'])));assert float(best['lambda_value'])==choices[job['id']]['selected_lambda']
 # Independent guard/tune recomputation of the chosen candidate from cached arrays.
 c=choices[job['id']];delta=np.asarray(c['new_delta_log_prior']);assert np.allclose(delta,np.log(expected)-np.log(np.asarray(c['effective_prior'])),atol=1e-14,rtol=0)
 for split in ['existing_validation','tune']:
  a=load(E1/'logits'/job['id']/f'{split}.npz',['y','logits']);pred=(a['logits'].astype('f8')+c['selected_lambda']*delta).argmax(1);cc=np.bincount(a['y'],minlength=20);weighted=f1_score(a['y'],pred,labels=np.arange(20),average='macro',sample_weight=1/cc[a['y']],zero_division=0)
  if split=='existing_validation':
   raw=f1_score(a['y'],a['logits'].argmax(1),labels=np.arange(20),average='macro',sample_weight=1/cc[a['y']],zero_division=0);assert weighted>=raw-.02-1e-12
  else:assert abs(weighted-c['selected_tune']['uniform_macro_f1'])<1e-12
old_records=read(E1/'results.json')['records'];checks=[];maximum=0.;reproduced=0
with threadpool_limits(limits=1):
 for job in p['jobs']:
  for dataset in p['evaluation']['datasets']:
   folder=OUT/'predictions'/job['id'];path=folder/f'{dataset}.npz';info=read(path.with_suffix('.json'));assert sha(path)==info['predictions_sha256']and info['selection_sha256']==sha(OUT/'selection.json');a=load(path);cached=load(E1/'logits'/job['id']/f'{dataset}.npz',['id','y']);assert np.array_equal(a['id'],cached['id'])and np.array_equal(a['y'],cached['y']);count=np.bincount(a['y'],minlength=20)
   for policy in p['evaluation']['policies']:
    r=next(r for r in s['records']if r['job']==job['id']and r['dataset']==dataset and r['policy']==policy);pred=a[policy]
    for metric,w in [('natural_macro_f1',None),('uniform_macro_f1',1/count[a['y']])]:
     value=f1_score(a['y'],pred,labels=np.arange(20),average='macro',sample_weight=w,zero_division=0);maximum=max(maximum,abs(value-r[metric]));assert abs(value-r[metric])<1e-10
    cm=np.bincount(a['y']*20+pred,minlength=400).reshape(20,20);assert np.array_equal(cm,r['confusion'])
    if policy in ['raw','original_e1_selected']:
     op='raw'if policy=='raw'else'selected_prior';old=next(o for o in old_records if o['job']==job['id']and o['dataset']==dataset and o['policy']==op);assert np.array_equal(cm,old['confusion']);reproduced+=1
    checks.append(dict(job=job['id'],dataset=dataset,policy=policy,independent_f1=True,confusion_exact=True))
oldboot=read(E1/'bootstrap_contract.json');assert sha(HERE/'inputs/evaluation_days_manifest.json')==oldboot['day_manifest_sha256'];daym=read(HERE/'inputs/evaluation_days_manifest.json')
for month in ['202504','202505']:
 r=next(r for r in daym['artifacts']if r['path']==f'evaluation_{month}_days.npz');assert sha(HERE/'inputs'/r['path'])==r['sha256']
assert (OUT/'selection.json').stat().st_mtime_ns<min(f.stat().st_mtime_ns for f in (OUT/'predictions').rglob('*.npz'))
result=dict(passed=True,protocol_sha256=sha(OUT/'protocol.json'),prior_counts_sha256=sha(OUT/'prior_counts.json'),selection_sha256=sha(OUT/'selection.json'),summary_sha256=sha(OUT/'summary.json'),source_count_from_saved_audit_rows_exact=True,native_boundary_day_checks=nativechecks,prior_smoothing_exact=True,selection_recomputed=True,chosen_guard_recomputed=True,original_e1_files_unchanged=True,old_raw_and_selected_confusions_reproduced=reproduced,new_readout_metrics_checked=len(checks),max_metric_error=float(maximum),selection_precedes_all_new_readout_files=True,original_day_mapping_manifest_unchanged=True,checks=checks)
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');status=read(OUT/'status.json');status.update(verification_passed=True,verification_sha256=sha(OUT/'verification.json'));(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['passed','old_raw_and_selected_confusions_reproduced','new_readout_metrics_checked','max_metric_error']}))
