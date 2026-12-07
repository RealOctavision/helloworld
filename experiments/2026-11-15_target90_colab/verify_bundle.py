"""Fresh-process executable bundle parity and isolated inference latency."""
from pathlib import Path
import sys,time,json
import numpy as np,torch
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'model_bundle'))
from inference_api import Predictor
assert (r/'final_complete.json').exists();torch.set_num_threads(2)
f=json.loads((r/'frozen_final.json').read_text());x=np.array(np.load(r/'confirmation/X.npy',mmap_mode='r')[:8192],dtype='f4');s=np.array(np.load(r/'confirmation/flowstats37.npy',mmap_mode='r')[:8192],dtype='f4');results={}
for tag in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']:
 m=Predictor(tag,device='cuda',bundle=r/'model_bundle');expected=np.load(r/'final_test/confirmation'/tag/'predictions.npy',mmap_mode='r')[:len(x)]
 pred=m.predict(x,s);assert np.array_equal(pred,expected),(tag,int((pred!=expected).sum()))
 invariant=None
 if tag.endswith('no_ipt'):
  xx=x[:1024].copy();ss=s[:1024].copy();rng=np.random.default_rng(7515);xx[:,0]=rng.uniform(0,65000,xx[:,0].shape);ss[:,20:]=ss[:,20:]*71+rng.uniform(0,100,ss[:,20:].shape)
  assert np.array_equal(m.predict(xx,ss),m.predict(x[:1024],s[:1024]));invariant=True
 for _ in range(5):m.predict(x[:1],s[:1])
 times=[]
 for _ in range(30):
  torch.cuda.synchronize();t=time.perf_counter();m.predict(x[:1],s[:1]);torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
 torch.cuda.synchronize();t=time.perf_counter();m.predict(x,s);torch.cuda.synchronize();elapsed=time.perf_counter()-t
 rec=m.record;results[tag]=dict(exact_prediction_parity_rows=len(x),no_timing_invariance=invariant,batch1_median_ms=float(np.median(times)),batch1_p95_ms=float(np.quantile(times,.95)),batch8192_rows_per_second=len(x)/elapsed,checkpoint_bytes=(r/'model_bundle'/rec['checkpoint']).stat().st_size,device=torch.cuda.get_device_name(),note='inference only; flow collection/observation delay excluded; single session after all training completed')
 cpu=Predictor(tag,device='cpu',bundle=r/'model_bundle');cp=cpu.predict(x[:1024],s[:1024]);agreement=float((cp==expected[:1024]).mean())
 assert agreement>=.999,(tag,'CPU prediction mismatch',agreement)
 results[tag]['cpu_smoke_rows']=1024;results[tag]['cpu_gpu_prediction_agreement']=agreement
 print('BUNDLE_VERIFIED',tag,json.dumps(results[tag]),flush=True);del m,cpu;torch.cuda.empty_cache()
(r/'bundle_verification.json').write_text(json.dumps(results,indent=2)+'\n')
