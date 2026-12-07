"""Fixed protocol CNN confirmation. Train never opens target evaluation files."""
from pathlib import Path
import argparse,hashlib,json,math,time,sys
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from model import Teacher
O=Path(__file__).resolve().parent;R=O.parents[1]
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def arrayhash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def statehash(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):h.update(n.encode());h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def transform(x,q,arm):
 x=x.copy()
 if arm=='raw':return x
 if arm=='zero8':x[:,:,:8]=0;return x
 if arm=='drop_long':
  keep=(x[:,1]!=0)&((q.astype(np.int16)&31)==0);order=np.argsort(~keep,axis=1,kind='stable');return np.take_along_axis(np.where(keep[:,None,:],x,0),order[:,None,:],axis=2)
 raise ValueError(arm)
def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
def overlap(x,t):
 a=keys(x);b=np.unique(keys(t));ix=np.searchsorted(b,a);return (ix<len(b))&(b[np.minimum(ix,len(b)-1)]==a)
def metric(y,pred):
 cm=np.bincount(y*20+pred,minlength=400).reshape(20,20);den=cm.sum(0)+cm.sum(1);f=np.divide(2*np.diag(cm),den,out=np.zeros(20),where=den>0);return {'n':len(y),'macro_f1':float(f.mean()*100),'accuracy':float(np.trace(cm)/len(y)*100) if len(y) else None,'f1':(f*100).tolist(),'confusion':cm.tolist()}
@torch.inference_mode()
def infer(m,x,device):
 m.eval();out=[]
 for i in range(0,len(x),512):out.append(m(torch.as_tensor(x[i:i+512],dtype=torch.float32,device=device)).cpu())
 z=torch.cat(out);assert torch.isfinite(z).all();return z

def train(p,device):
 man=json.loads((O/'prepared/manifest.json').read_text());checkpoint=R/p['pretrained_checkpoint'];assert digest(checkpoint)==p['pretrained_sha256'];(O/'fits').mkdir(exist_ok=True)
 for month in p['train_months']:
  vp=O/f'prepared/val_{month}.npz';assert digest(vp)==man['artifacts'][vp.name];val=dict(np.load(vp))
  for seed in p['seeds']:
   tp=O/f'prepared/train_{month}_s{seed}.npz';assert digest(tp)==man['artifacts'][tp.name];tr=dict(np.load(tp));assert np.bincount(tr['y'],minlength=20).tolist()==[p['train_per_class']]*20;assert not np.intersect1d(tr['id'],val['id']).size
   for arm in p['arms']:
    folder=O/f'fits/{month}_{seed}_{arm}';folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():
     old=json.loads((folder/'done.json').read_text());assert old['protocol_sha256']==digest(O/'protocol.json');assert old['best_sha256']==digest(folder/'best.pt');continue
    if (folder/'history.json').exists():raise RuntimeError(f'Partial fit preserved; explicit resume required: {folder}')
    X=transform(tr['X'],tr['qp'],arm);V=transform(val['X'],val['qp'],arm);m=Teacher(checkpoint,seed).to(device);initial=statehash(m);bn={n:b.detach().cpu().clone() for n,b in m.named_buffers() if 'running_' in n or 'num_batches_tracked' in n};x=torch.tensor(X,dtype=torch.float32,device=device);y=torch.tensor(tr['y'],dtype=torch.long,device=device);steps=math.ceil(len(y)/p['batch_size']);total=steps*p['epochs'];warm=steps*p['warmup_epochs'];opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    def factor(s):return (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*min(s-warm,total-warm)/(total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,factor);torch.manual_seed(seed+30000);history=[];best=None;order=hashlib.sha256();started=time.perf_counter()
    meta={'month':month,'seed':seed,'arm':arm,'protocol_sha256':digest(O/'protocol.json'),'initial_state_sha256':initial,'train_ids_sha256':arrayhash(tr['id']),'train_labels_sha256':arrayhash(tr['y']),'val_ids_sha256':arrayhash(val['id']),'train_input_sha256':arrayhash(X),'validation_transformed_overlap':int(overlap(V,X).sum()),'train_empty':int((X[:,1]==0).all(1).sum()),'val_empty':int((V[:,1]==0).all(1).sum()),'device':device,'parameters':sum(t.numel() for t in m.parameters())};dump(folder/'start.json',meta)
    for epoch in range(p['epochs']):
     m.train();perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch));order.update(perm.numpy().tobytes());loss_sum=torch.zeros((),device=device)
     for ix in perm.to(device).split(p['batch_size']):
      opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[ix]),y[ix]);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True);opt.step();sched.step();loss_sum+=loss.detach()*len(ix)
     logits=infer(m,V,device);vm=metric(val['y'],logits.argmax(1).numpy());ce=float(F.cross_entropy(logits,torch.tensor(val['y'],dtype=torch.long)));rec={'epoch':epoch+1,'train_loss':float(loss_sum.detach().cpu())/len(y),'val_f1':vm['macro_f1'],'val_ce':ce,'seconds':time.perf_counter()-started};history.append(rec);key=(vm['macro_f1'],-ce,-epoch)
     if best is None or key>best:
      best=key;torch.save({'model':{n:t.detach().cpu() for n,t in m.state_dict().items()},'epoch':epoch+1,'meta':meta},folder/'best.pt')
     dump(folder/'history.json',history);dump(O/'status.json',{'phase':'train','month':month,'seed':seed,'arm':arm,**rec})
     if (epoch+1)%10==0:print(json.dumps({'month':month,'seed':seed,'arm':arm,**rec}),flush=True)
    assert all(torch.equal(bn[n],b.detach().cpu()) for n,b in m.named_buffers() if n in bn)
    meta.update({'epochs_completed':p['epochs'],'updates':total,'batch_order_sha256':order.hexdigest(),'best_epoch':int(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['epoch']),'best_validation_f1':best[0],'best_sha256':digest(folder/'best.pt'),'seconds':time.perf_counter()-started});dump(folder/'done.json',meta);del m,x,y,opt,sched;torch.mps.empty_cache() if device=='mps' else None
 dump(O/'training_complete.json',{'protocol_sha256':digest(O/'protocol.json'),'fits':len(list((O/'fits').glob('*/done.json'))),'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

def evaluate(p,device):
 complete=json.loads((O/'training_complete.json').read_text());assert complete['fits']==len(p['train_months'])*len(p['arms'])*len(p['seeds']);assert complete['protocol_sha256']==digest(O/'protocol.json');(O/'evaluation').mkdir(exist_ok=True);man=json.loads((O/'prepared/manifest.json').read_text());result=[]
 for target in sorted(set(p['target_months'].values())):
  ep=O/f'prepared/eval_{target}.npz';assert digest(ep)==man['artifacts'][ep.name];ev=dict(np.load(ep));y=ev['y'];date,days=np.unique(ev['day'],return_inverse=True);empty=~((ev['X'][:,1]!=0)&((ev['qp'].astype(np.int16)&31)==0)).any(1);matrices={a:transform(ev['X'],ev['qp'],a) for a in p['arms']}
  for month in [v for v in p['train_months'] if p['target_months'][str(v)]==target]:
   for seed in p['seeds']:
    tr=dict(np.load(O/f'prepared/train_{month}_s{seed}.npz'));assert not np.intersect1d(tr['id'],ev['id']).size;over={a:overlap(matrices[a],transform(tr['X'],tr['qp'],a)) for a in p['arms']};common=~np.logical_or.reduce(list(over.values()));inits=[];orders=[]
    for arm in p['arms']:
     name=f'{month}_{seed}_{arm}';out=O/f'evaluation/{name}.json';folder=O/f'fits/{name}';done=json.loads((folder/'done.json').read_text());inits.append(done['initial_state_sha256']);orders.append(done['batch_order_sha256']);assert digest(folder/'best.pt')==done['best_sha256']
     if out.exists():result.append(json.loads(out.read_text()));continue
     m=Teacher(R/p['pretrained_checkpoint'],seed).to(device);payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True);m.load_state_dict(payload['model'],strict=True);started=time.perf_counter();logits=infer(m,matrices[arm],device);pred=logits.argmax(1).numpy().astype(np.int64);row={'train_month':month,'test_month':target,'seed':seed,'arm':arm,'best_sha256':done['best_sha256'],'best_epoch':done['best_epoch'],'protocol_sha256':digest(O/'protocol.json'),'eval_artifact_sha256':digest(ep),'prediction_seconds':time.perf_counter()-started,'transformed_overlap':int(over[arm].sum()),'scores':{name:metric(y[mask],pred[mask]) for name,mask in {'all':np.ones(len(y),bool),'common_unseen':common,'drop_nonempty':~empty,'drop_empty':empty}.items()}}
     dc=np.bincount(days*400+y*20+pred,minlength=len(date)*400).reshape(len(date),20,20);np.savez_compressed(O/f'evaluation/{name}_pred.npz',id=ev['id'],y=y,pred=pred,common_unseen=common,drop_empty=empty,dates=date,day_confusion=dc);dump(out,row);result.append(row);dump(O/'status.json',{'phase':'eval','train_month':month,'target':target,'seed':seed,'arm':arm,'f1':row['scores']['all']['macro_f1']});print('EVAL',month,target,seed,arm,row['scores']['all']['macro_f1'],flush=True);del m,logits;torch.mps.empty_cache() if device=='mps' else None
    assert len(set(inits))==1 and len(set(orders))==1
 dump(O/'results.json',{'protocol_sha256':digest(O/'protocol.json'),'results':result})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['train','eval']);ap.add_argument('--device',default='mps');a=ap.parse_args();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=json.loads((O/'protocol.json').read_text())
 for f,h in p['code_sha256'].items():assert digest(O/f)==h, f
 assert digest(O/'prepared/manifest.json')==p['manifest_sha256'];assert a.device!='mps' or torch.backends.mps.is_available();train(p,a.device) if a.phase=='train' else evaluate(p,a.device)
if __name__=='__main__':main()
