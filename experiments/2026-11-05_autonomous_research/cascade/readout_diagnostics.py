"""Post-freeze descriptive controls: no threshold/model changes."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cascade as c
import numpy as np
import torch

def controls():
 p=c.read(c.OUT/'protocol.json');rows=[];daily=[]
 dm=c.read(c.HERE/'inputs/evaluation_days_manifest.json')
 for s in [j for j in p['jobs']if j['variant']!='teacher']:
  t=next(j for j in p['jobs']if j['variant']=='teacher'and j['seed']==s['seed'])
  for split in p['splits']:
   a,ab=c.cached(s,split);b,bb=c.cached(t,split);y=a['y'];sp=a['logits'].argmax(1);tp=b['logits'].argmax(1);m=c.margin(a['logits'])
   benefit=(sp!=y)&(tp==y);harm=(sp==y)&(tp!=y);days=a.get('day')
   if split.startswith('2025'):
    entry=next(d for d in dm['artifacts']if d['path']==f'evaluation_{split}_days.npz');path=c.HERE/'inputs'/entry['path']
    assert c.sha(path)==entry['sha256']and entry['source_sha256']==ab['input_sha256']
    d=c.load(path);assert np.array_equal(d['id'],a['id']);days=d['day']
   for th in p['thresholds'][s['id']]:
    gate=c.route(m,th['budget'],th['threshold']);rate=gate.mean();pred=np.where(gate,tp,sp)
    random_expected=(sp==y).mean()+rate*((tp==y).mean()-(sp==y).mean())
    rows.append(dict(student=s['id'],split=split,budget=th['budget'],actual_defer_rate=float(rate),cascade_accuracy=float((pred==y).mean()),same_actual_count_random_expected_accuracy=float(random_expected),cascade_minus_random_expected_accuracy=float((pred==y).mean()-random_expected),routed_both_correct=int((gate&(sp==y)&(tp==y)).sum()),routed_both_wrong=int((gate&(sp!=y)&(tp!=y)).sum()),routed_rescue=int((gate&benefit).sum()),routed_harm=int((gate&harm).sum())))
    if days is not None:
     for day in np.unique(days):
      mask=days==day;daily.append(dict(student=s['id'],split=split,budget=th['budget'],day=int(day),n=int(mask.sum()),deferred=int((mask&gate).sum()),actual_defer_rate=float(gate[mask].mean()),accuracy=float((pred[mask]==y[mask]).mean()),gained=int((gate&benefit&mask).sum()),harmed=int((gate&harm&mask).sum()),cost_note='Routing counts only; no wall-clock extrapolation'))
 c.writecsv(c.OUT/'random_routing_control.csv',rows);c.writecsv(c.OUT/'daily_deference.csv',daily)
 c.dump(c.OUT/'diagnostic_control_contract.json',dict(created_utc=c.utc(),protocol_sha256=c.sha(c.OUT/'protocol.json'),code_sha256=c.sha(Path(__file__)),random='Exact expected accuracy over uniform random subsets with the SAME actual deferred count; no label-based selection; no random Monte Carlo error',daily='Observed deference count/rate per day, not independently benchmarked daily latency',thresholds_unchanged=True))

@torch.inference_mode()
def baselines():
 p=c.read(c.OUT/'protocol.json');query=np.array(p['benchmark']['query_indices']);raw=c.load(c.Q1/'inputs/google_only20_validation.npz')['X'][query];rows=[]
 for j in p['jobs']:
  model=c.loadmodel(j);cache,_=c.cached(j,'existing_validation');expected=cache['logits'][query].argmax(1)
  for batch in [1,128]:
   times=[]
   for repeat in range(3):
    start=time.perf_counter();pred=[]
    for begin in range(0,len(raw),batch):pred.append(model(torch.tensor(raw[begin:begin+batch],dtype=torch.float32)).argmax(1))
    elapsed=time.perf_counter()-start
    assert np.array_equal(torch.cat(pred).numpy(),expected)
    if repeat:times.append(elapsed)
   rows.append(dict(job=j['id'],variant=j['variant'],seed=j['seed'],batch_size=batch,n=len(raw),repeat1_seconds=times[0],repeat2_seconds=times[1],mean_ms_per_flow=float(np.mean(times)*1000/len(raw)),prediction_cache_parity=True))
 c.writecsv(c.OUT/'cpu_standalone_baselines.csv',rows)
if __name__=='__main__':
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 with torch.backends.nnpack.flags(enabled=False):globals()[sys.argv[1]]()
