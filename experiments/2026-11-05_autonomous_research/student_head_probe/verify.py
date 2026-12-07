"""Independent E6 metrics, source/checkpoint identity and small cosine reference."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
BASE=Path(__file__).resolve().parent;HERE=BASE.parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p,fields=None):
 with np.load(p,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
p=read(BASE/'protocol.json');s=read(BASE/'summary.json');assert s['protocol_sha256']==sha(BASE/'protocol.json')
for name,digest in p['code_sha256'].items():assert sha(ROOT/name)==digest
for name,spec in p['jobs'].items():assert sha(HERE/spec['checkpoint'])==spec['checkpoint_sha256']
source={};checks=[];maximum=0.
for pop,spec in p['populations'].items():
 path=(HERE if spec['source_root']=='HERE'else ROOT)/spec['source'];assert sha(path)==spec['sha256'];source[pop]=load(path,['id','y'])
with threadpool_limits(limits=1):
 for r in s['records']:
  if r['method']!='student64_1nn':
   assert sha(ROOT/r['prediction_source'])==r['predictions_sha256'];continue
  path=BASE/'predictions'/r['job']/r['population']/'predictions.npz';assert sha(path)==r['predictions_sha256'];d=load(path);q=source[r['population']]
  assert np.array_equal(d['id'],q['id'])and np.array_equal(d['y'],q['y'])
  tr=load(HERE/p['jobs'][r['job']]['job']['train_path'],['id','y']);order=np.argsort(tr['id']);j=np.searchsorted(tr['id'][order],d['nearest_support_id']);assert np.array_equal(tr['id'][order][j],d['nearest_support_id'])and np.array_equal(tr['y'][order][j],d['predicted_label'])
  weights=1/np.bincount(q['y'],minlength=20)[q['y']]
  for metric,w in [('macro_f1',None),('uniform_macro_f1',weights)]:
   value=f1_score(q['y'],d['predicted_label'],labels=np.arange(20),average='macro',sample_weight=w);maximum=max(maximum,abs(value-r[metric]));assert abs(value-r[metric])<1e-10
  checks.append(dict(job=r['job'],population=r['population'],rows=r['n'],source_order_match=True,neighbor_label_match=True,independent_f1_match=True))
references=[]
for name,spec in p['jobs'].items():
 tr=load(HERE/spec['job']['train_path'],['id','y']);order=np.argsort(tr['id'],kind='stable');sf=np.asarray(np.load(BASE/f'features/{name}/support.npy',mmap_mode='r')[order],dtype='f8');q=np.asarray(np.load(BASE/f'features/{name}/march_late_validation.npy',mmap_mode='r')[:32],dtype='f8')
 z=q@sf.T;nn=z.argmax(1);old=load(BASE/f'predictions/{name}/march_late_validation/predictions.npz',['predicted_label','nearest_support_id']);neighbor=float(np.mean(tr['id'][order][nn]==old['nearest_support_id'][:32]));label=float(np.mean(tr['y'][order][nn]==old['predicted_label'][:32]));margin=np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2]
 references.append(dict(job=name,queries=32,float64_neighbor_agreement=neighbor,float64_label_agreement=label,minimum_float64_margin=float(margin.min())));assert label==1.0,references[-1]
cachechecks=[]
for key,m in s['feature_caches'].items():
 assert m['full_state_unchanged']and m['encoder_state_unchanged']and m['parity']['hook_pool_identity_exact']and m['parity']['head_reconstruction_exact']
 if not key.endswith('/support'):assert m['original_cpu_head_disagreements']==0
 cachechecks.append(dict(cache=key,parity_exact=True,states_unchanged=True,original_head_disagreements=m['original_cpu_head_disagreements']))
# Paired real cases are descriptive: no intervention or new selection.
overlaps=[]
for name,spec in p['jobs'].items():
 period=spec['job']['train_path'].split('e2_')[1].split('_s')[0];seed=spec['job']['seed']
 for pop in ['202504','202505']:
  y=source[pop]['y'];a=load(HERE/f'e2_evaluation/long10000/predictions/{name}/{pop}/predictions.npz',['predicted_label'])['predicted_label'];b=load(BASE/f'predictions/{name}/{pop}/predictions.npz',['predicted_label'])['predicted_label'];c=load(HERE/f'frozen_update/predictions/e2_{period}_s{seed}/{pop}/1nn/predictions.npz',['predicted_label'])['predicted_label']
  public_gap=(c==y)&(a!=y);recovered=public_gap&(b==y);harmed=(a==y)&(b!=y);fixed=(a!=y)&(b==y)
  overlaps.append(dict(job=name,period=period,seed=seed,population=pop,n=len(y),public_correct_original_wrong=int(public_gap.sum()),recovered_by_student1nn=int(recovered.sum()),fraction_public_gap_cases_recovered=float(recovered.sum()/public_gap.sum()),old_correct_student1nn_wrong=int(harmed.sum()),old_wrong_student1nn_correct=int(fixed.sum())))
with (BASE/'paired_error_cases.csv').open('w',newline='')as f:w=csv.DictWriter(f,list(overlaps[0]));w.writeheader();w.writerows(overlaps)
result=dict(passed=True,protocol_sha256=sha(BASE/'protocol.json'),summary_sha256=sha(BASE/'summary.json'),new_metrics_recomputed=len(checks),reused_predictions_hash_checked=48,max_metric_absolute_error=float(maximum),new_prediction_checks=checks,float64_reference=references,feature_checks=cachechecks)
(BASE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');status=read(BASE/'status.json');status.update(verification_passed=True,verification_sha256=sha(BASE/'verification.json'));(BASE/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(dict(passed=True,new_records=len(checks),max_metric_absolute_error=float(maximum),float64_reference=references)))
