"""R05 paired past/mixed comparison with equal per-class counts and budgets."""
from pathlib import Path
import argparse,json,time,hashlib,math,gc,sys,os
import numpy as np
H=Path('/content/revision53');sys.path.insert(0,str(H));D=H/'matched';D.mkdir(exist_ok=True)
C=53
SEED=int(os.environ.get('REVISION_SEED','9511'))
RESULTS=D/('results' if SEED==9511 else f'results_s{SEED}')

def dump(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def load(name):return {k:np.load(D/name/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','id','month','day','gh']}
def save(name,parts):
 out=D/name;out.mkdir(exist_ok=True);keys=['X','s','y','id','month','day','gh'];n=sum(len(b['y']) for b in parts)
 for k in keys:
  a=np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=parts[0][k].dtype,shape=(n,*parts[0][k].shape[1:]));pos=0
  for b in parts:a[pos:pos+len(b['y'])]=b[k];pos+=len(b['y'])
  a.flush();del a
 y=np.load(out/'y.npy');ids=np.load(out/'id.npy');dump(out/'manifest.json',dict(rows=n,support=np.bincount(y,minlength=C).tolist(),ids_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()))
def prepare():
 import tables
 from prepare import read,priority
 if (D/'ready.json').exists():return
 start=time.monotonic();hashes=[];parts={'calibration':[],'selection':[],'test':[]}
 with tables.open_file(H/'XS.h5') as h:
  for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
   d=read(node);hashes.append(d['gh']);m=int(node.name[1:7]);key='calibration' if m==202501 else 'selection' if m==202502 else 'test' if m in [202503,202504,202505] else None
   if key:parts[key].append(d)
   if j%60==0:print('XS_HASH',j,round(time.monotonic()-start,1),flush=True)
 known=np.unique(np.ascontiguousarray(np.concatenate(hashes)).view('V16').ravel());del hashes
 for k,v in parts.items():save(k,v)
 del parts;gc.collect();buckets={k:[None]*C for k in ['past','mixed']};population={k:np.zeros(C,'i8') for k in buckets}
 with tables.open_file(H/'M.h5') as h:
  for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
   d=read(node);q=np.ascontiguousarray(d['gh']).view('V16').ravel();pos=np.searchsorted(known,q);keep=(pos==len(known))|(known[np.minimum(pos,len(known)-1)]!=q)
   d={k:v[keep] for k,v in d.items()};d['priority']=priority(d['id']);arms=['mixed','past'] if int(node.name[1:7])<=202412 else ['mixed']
   for arm in arms:
    population[arm]+=np.bincount(d['y'],minlength=C)
    for c in np.unique(d['y']):
     ix=np.flatnonzero(d['y']==c);b={k:v[ix] for k,v in d.items()};old=buckets[arm][c]
     if old is not None:b={k:np.concatenate([old[k],v]) for k,v in b.items()}
     if len(b['y'])>30000:
      ii=np.argpartition(b['priority'],29999)[:30000];b={k:v[ii] for k,v in b.items()}
     buckets[arm][c]=b
   if j%30==0:print('M_PREP',j,round(time.monotonic()-start,1),flush=True)
 assert all(b is not None for bs in buckets.values() for b in bs)
 counts=np.minimum.reduce([population['past'],population['mixed'],np.full(C,30000)])
 assert (counts>0).all()
 for arm in ['past','mixed']:
  parts=[]
  for c,b in enumerate(buckets[arm]):
   ii=np.argsort(b['priority'],kind='stable')[:counts[c]];parts.append({k:v[ii] for k,v in b.items() if k!='priority'})
  save('train_'+arm,parts)
 del buckets,parts;gc.collect()
 train=[load('train_'+a) for a in ['past','mixed']];test=load('test')
 for td in train:
  assert np.array_equal(np.bincount(td['y'],minlength=C),counts)
  assert not np.intersect1d(td['id'],test['id']).size
  q=np.ascontiguousarray(td['gh']).view('V16').ravel();pos=np.searchsorted(known,q);assert np.all((pos==len(known))|(known[np.minimum(pos,len(known)-1)]!=q))
 prior=np.asarray(population['past'],dtype='f8');prior/=prior.sum();sample=np.sqrt(prior);sample/=sample.sum()
 dump(D/'ready.json',dict(per_class_train=counts.tolist(),train_rows=int(counts.sum()),past_population=population['past'].tolist(),mixed_population=population['mixed'].tolist(),common_sample_prior=sample.tolist(),past_months=[202406,202412],mixed_months=[202406,202505],all_XS_size_direction_groups_excluded=True,train_test_id_overlap=0,calibration='XS January 2025',selection='XS February 2025',test='XS March-May 2025',test_rows=len(test['y']),test_for_model_selection=False,elapsed=time.monotonic()-start))
 print('MATCHED_PREPARED',counts.sum(),len(test['y']),round(time.monotonic()-start,1),flush=True)

def metric(y,p):
 cm=np.bincount(y.astype('i8')*C+p,minlength=C*C).reshape(C,C);den=cm.sum(0)+cm.sum(1)
 return dict(macro_f1=float(np.divide(2*cm.diagonal(),den,out=np.zeros(C),where=den>0).mean()),accuracy=float(np.trace(cm)/cm.sum()),confusion=cm.tolist(),rows=len(y))

def train(arm,kind):
 import torch,xgboost as xgb
 from torch.nn import functional as F
 from core import Classifier,setup,calibration
 from context_model import ContextClassifier
 from features import stats69
 from fit_bias import fit
 setup(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False
 o=RESULTS/arm/kind;o.mkdir(parents=True,exist_ok=True)
 if (o/'result.json').exists():return
 seed=SEED;start=time.monotonic();ready=json.loads((D/'ready.json').read_text());q=np.array(ready['common_sample_prior']);td=load('train_'+arm);cal=load('calibration');val=load('selection');test=load('test')
 config=dict(seed=seed,readout='position',bn_mode='train',context_scope='stats',context_seed=seed)
 if kind=='first30':m=Classifier(seed,'with_ipt','position','public','train').cuda();steps=24000;lrs=[2e-4]
 else:
  ck=torch.load(RESULTS/arm/'first30/model.pt',map_location='cpu',weights_only=True);m=ContextClassifier(config,'with_ipt').cuda();m.base.load_state_dict(ck['state']);steps=16000;lrs=[5e-5,5e-4]
 initial_sha=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
 x=np.asarray(td['X'],dtype='f4');y=np.array(td['y'],dtype='i8');f=stats69(td['s'],'with_ipt') if kind=='whole' else None;buckets=[np.flatnonzero(y==c) for c in range(C)]
 groups=[dict(params=m.parameters(),lr=lrs[0])] if kind=='first30' else [dict(params=m.base.parameters(),lr=lrs[0]),dict(params=[p for n,p in m.named_parameters() if not n.startswith('base.')],lr=lrs[1])]
 opt=torch.optim.AdamW(groups,weight_decay=.01);torch.manual_seed(seed);rng=np.random.default_rng(seed);order=hashlib.sha256();label_order=hashlib.sha256()
 dump(o/'protocol.json',dict(arm=arm,kind=kind,seed=seed,steps=steps,batch=128,lrs=lrs,train_rows=len(y),sample_prior=q.tolist(),initial_state_sha256=initial_sha,parameters=sum(p.numel() for p in m.parameters()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),test_opened=False))
 for step in range(1,steps+1):
  labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);u=rng.random(128);j=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)])
  order.update(j.tobytes());label_order.update(labels.tobytes());m.train();rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
  for pg,lr in zip(opt.param_groups,lrs):pg['lr']=lr*rate
  xx=torch.as_tensor(x[j],device='cuda');z=m(xx) if kind=='first30' else m(xx,torch.as_tensor(f[j],device='cuda'));loss=F.cross_entropy(z,torch.as_tensor(y[j],device='cuda'));opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
  if step%1000==0:assert torch.isfinite(loss) and torch.isfinite(norm);print('TRAIN',arm,kind,step,round(time.monotonic()-start,1),flush=True)
 torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},config=config),o/'model.pt');del x,f,opt;gc.collect()
 @torch.inference_mode()
 def infer(d):
  m.eval();z=np.empty((len(d['y']),C),'f4')
  for lo in range(0,len(z),2048):
   xx=torch.as_tensor(np.array(d['X'][lo:lo+2048],dtype='f4'),device='cuda');zz=m(xx) if kind=='first30' else m(xx,torch.as_tensor(stats69(d['s'][lo:lo+2048],'with_ipt'),device='cuda'));z[lo:lo+len(xx)]=zz.cpu().numpy()
  return z
 cz=infer(cal);vz=infer(val)
 tree=None
 if kind=='whole':
  ty=np.array(td['y']);sup=np.bincount(ty,minlength=C);w=(len(ty)/(C*sup))[ty].astype('f4');tr=xgb.QuantileDMatrix(stats69(td['s'],'with_ipt'),label=ty,weight=w,max_bin=128,nthread=2)
  params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_bin=128,max_depth=7,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=seed,nthread=2)
  tree=xgb.train(params,tr,num_boost_round=400);tree.save_model(o/'tree.ubj');del tr;gc.collect()
  def tree_infer(d):
   out=np.empty((len(d['y']),C),'f4')
   for lo in range(0,len(out),65536):out[lo:lo+65536]=tree.predict(xgb.DMatrix(stats69(d['s'][lo:lo+65536],'with_ipt'),nthread=2),output_margin=True)
   return out
  cz=.75*cz+.25*tree_infer(cal);vz=.75*vz+.25*tree_infer(val)
 # Shared January target prior: both arms use identical calibration and sampling priors.
 prior=np.bincount(cal['y'],minlength=C).astype('f8');prior/=prior.sum()
 init=calibration(cz,cal['y'],prior,q);bb,_=fit(cz,cal['y'],init['bias']);candidates=[]
 for strength in [0,.5,1]:
  b=np.array(init['bias'])+strength*(bb-np.array(init['bias']));candidates.append(dict(strength=strength,bias=b.tolist(),selection_f1=metric(val['y'],(vz+b).argmax(1))['macro_f1']))
 best=max(candidates,key=lambda r:(r['selection_f1'],-r['strength']));dump(o/'frozen.json',dict(selected=best,candidates=candidates,test_opened=False))
 tz=infer(test)
 if tree is not None:tz=.75*tz+.25*tree_infer(test)
 pred=(tz+np.array(best['bias'])).argmax(1);np.save(o/'predictions.npy',pred.astype('i2'))
 result=dict(evaluation=metric(test['y'],pred),by_month={str(month):metric(test['y'][test['month']==month],pred[test['month']==month]) for month in [202503,202504,202505]},selected=best,batch_index_order_sha256=order.hexdigest(),class_order_sha256=label_order.hexdigest(),initial_state_sha256=initial_sha,elapsed=time.monotonic()-start)
 dump(o/'result.json',result);print('COMPLETE',arm,kind,result['evaluation']['macro_f1'],round(time.monotonic()-start,1),flush=True)
 del m,tree,cz,vz,tz;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','train']);p.add_argument('--arm',choices=['past','mixed']);p.add_argument('--kind',choices=['first30','whole']);a=p.parse_args()
 if a.phase=='prepare':prepare()
 else:train(a.arm,a.kind)
