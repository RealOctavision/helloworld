"""E09: nested M data caps crossed with checkpoints of one fixed 32k schedule."""
from pathlib import Path
import sys,time,json,hashlib,math,subprocess,gc
H=Path('/content/review53');sys.path.insert(0,str(H))
if '--start' in sys.argv:
 p=subprocess.Popen([sys.executable,'-u',__file__,*(['--run-now'] if '--run-now' in sys.argv else [])],stdout=(H/'data_budget.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True);print('DATA_BUDGET_PID',p.pid,flush=True);sys.exit(0)
start_wait=time.monotonic()
while '--run-now' not in sys.argv and 'FOLLOWUP_CAMPAIGN_DONE' not in (H/'campaign.log').read_text():
 if time.monotonic()-start_wait>3*3600:raise TimeoutError('main campaign still active')
 time.sleep(10)
import campaign as c
import numpy as np,torch
from torch.nn import functional as F
O=c.O/'data_budget';O.mkdir(exist_ok=True);td=c.data('train');cal=c.data('calibration');ci=c.ix_probe(cal);test=c.data('confirmation')
pop=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum();q=np.sqrt(pop);q/=q.sum();seed=9511
for cap in [30000,100000]:
 out=O/str(cap);out.mkdir(exist_ok=True)
 if (out/'result_32000.json').exists():continue
 ix=np.load(H/f'data/train/cap{cap}.npy');x=np.asarray(td['X'][ix],dtype='f4');y=np.array(td['y'][ix],dtype='i8');buckets=[np.flatnonzero(y==k) for k in range(53)]
 m=c.Classifier(seed,'with_ipt','position','public','train').cuda();opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=.01);rng=np.random.default_rng(seed);torch.manual_seed(seed);order=hashlib.sha256();seen=np.zeros(len(ix),bool);start=time.monotonic()
 c.dump(out/'protocol.json',dict(seed=seed,cap=cap,train_rows=len(ix),initialization='public QUIC22, no M-adapted initialization',steps=32000,checkpoints=[16000,32000],batch=128,lr=2e-4,sampling='same square-root M population prior for both caps',schedule='one fixed cosine32k trajectory;16k is an intermediate checkpoint',train_ids_sha256=hashlib.sha256(np.asarray(td['id'][ix],dtype='<i8').tobytes()).hexdigest(),scope='one-seed nested M caps; not the previous M versus ORIG expansion',execution='shared A100 with independent main campaign; fixed-update comparison, no wall-time benchmark'))
 for step in range(1,32001):
  labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);u=rng.random(128);j=np.array([buckets[k][min(int(v*len(buckets[k])),len(buckets[k])-1)] for k,v in zip(labels,u)]);seen[j]=True;order.update(np.asarray(td['id'][ix[j]],dtype='<i8').tobytes());m.train()
  rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/32000))/2);opt.param_groups[0]['lr']=2e-4*rate
  z=m(torch.as_tensor(x[j],device='cuda'));loss=F.cross_entropy(z,torch.as_tensor(y[j],device='cuda'));opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();assert torch.isfinite(loss) and torch.isfinite(norm)
  if step%4000==0:print('DATA_BUDGET_TRAIN',cap,step,round(time.monotonic()-start,1),flush=True)
  if step in [16000,32000]:
   cz=c.infer(m,cal,ci);tz=c.infer(m,test);b,_=c.fit(cz,cal['y'][ci],c.calibration(cz,cal['y'][ci],pop,q)['bias']);pred=(tz+b).argmax(1)
   c.dump(out/f'result_{step}.json',dict(evaluation=c.slim(c.metric(test['y'],pred)),seen_unique=int(seen.sum()),sampled_draws=step*128,train_pool=len(ix),step=step,bias=b.tolist(),batch_order_sha256=order.hexdigest(),elapsed_seconds=time.monotonic()-start));np.save(out/f'predictions_{step}.npy',pred.astype('i2'));torch.save(dict(state=m.state_dict(),config=dict(seed=seed,arm='with_ipt',readout='position',bn_mode='train')),out/f'model_{step}.pt');print('DATA_BUDGET_COMPLETE',cap,step,c.metric(test['y'],pred)['macro_f1'],flush=True)
 del m,opt,x,y;gc.collect();torch.cuda.empty_cache()
print('DATA_BUDGET_DONE',flush=True)
