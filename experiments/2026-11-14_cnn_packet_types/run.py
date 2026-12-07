"""Frozen comparison: retained PPI, true type embeddings, within-flow shuffled types."""
from pathlib import Path
import argparse, hashlib, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import Teacher, type_features

O=Path(__file__).resolve().parent; R=O.parents[1]
PREVIOUS=R/'experiments/2026-11-14_cnn_temporal_confirmation'
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    p=Path(p); t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def arrayhash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def statehash(m,base_only=False):
    h=hashlib.sha256()
    for n,t in sorted(m.state_dict().items()):
        if base_only and n.startswith('type_embedding.'):continue
        h.update(n.encode());h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
def overlap(x,t):
    a=keys(x);b=np.unique(keys(t));ix=np.searchsorted(b,a);return (ix<len(b))&(b[np.minimum(ix,len(b)-1)]==a)
def metric(y,pred):
    cm=np.bincount(y*20+pred,minlength=400).reshape(20,20);den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*np.diag(cm),den,out=np.zeros(20),where=den>0)
    recall=np.divide(np.diag(cm),cm.sum(1),out=np.zeros(20),where=cm.sum(1)>0)
    return {'n':len(y),'macro_f1':float(f.mean()*100),'accuracy':float(np.trace(cm)/len(y)*100) if len(y) else None,'macro_recall':float(recall.mean()*100),'f1':(f*100).tolist(),'recall':(recall*100).tolist(),'confusion':cm.tolist()}
@torch.inference_mode()
def infer(m,x,t,device):
    m.eval();out=[]
    for i in range(0,len(x),512):
        out.append(m(torch.as_tensor(x[i:i+512],dtype=torch.float32,device=device),torch.as_tensor(t[i:i+512],dtype=torch.float32,device=device)).cpu())
    z=torch.cat(out);assert torch.isfinite(z).all();return z
def load_data(name,man):
    path=O/'prepared'/name;assert digest(path)==man['artifacts'][name]
    return dict(np.load(path))

def train(p,device):
    man=json.loads((O/'prepared/manifest.json').read_text());checkpoint=R/p['pretrained_checkpoint']
    assert digest(checkpoint)==p['pretrained_sha256'];(O/'fits').mkdir(exist_ok=True);references=[]
    for month in p['train_months']:
        val=load_data(f'val_{month}.npz',man)
        for seed in p['seeds']:
            tr=load_data(f'train_{month}_s{seed}.npz',man)
            assert np.bincount(tr['y'],minlength=20).tolist()==[200]*20
            assert not np.intersect1d(tr['id'],val['id']).size
            prior=PREVIOUS/f'fits/{month}_{seed}_raw';old=json.loads((prior/'done.json').read_text())
            assert digest(prior/'best.pt')==old['best_sha256']
            assert digest(prior/'best.pt')==p['baseline_checkpoints'][f'{month}_{seed}']['best_sha256']
            assert old['train_ids_sha256']==arrayhash(tr['id']) and old['val_ids_sha256']==arrayhash(val['id'])
            references.append({'month':month,'seed':seed,'path':str(prior.relative_to(R)),'done_sha256':digest(prior/'done.json'),'checkpoint_sha256':old['best_sha256']})
            for arm in p['train_arms']:
                folder=O/f'fits/{month}_{seed}_{arm}';folder.mkdir(exist_ok=True)
                if (folder/'done.json').exists():
                    done=json.loads((folder/'done.json').read_text());assert done['protocol_sha256']==digest(O/'protocol.json');assert done['best_sha256']==digest(folder/'best.pt');continue
                if (folder/'history.json').exists():raise RuntimeError(f'Partial fit preserved: {folder}')
                T=type_features(tr['X'],tr['qp'],arm,seed,month*10+1)
                V=type_features(val['X'],val['qp'],arm,seed,month*10+2)
                m=Teacher(checkpoint,seed).to(device)
                assert statehash(m,True)==old['initial_state_sha256']
                bn={n:b.detach().cpu().clone() for n,b in m.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
                x=torch.tensor(tr['X'],dtype=torch.float32,device=device);t=torch.tensor(T,device=device);y=torch.tensor(tr['y'],dtype=torch.long,device=device)
                steps=math.ceil(len(y)/p['batch_size']);total=steps*p['epochs'];warm=steps*p['warmup_epochs']
                opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
                def factor(s):return (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*min(s-warm,total-warm)/(total-warm)))
                sched=torch.optim.lr_scheduler.LambdaLR(opt,factor);torch.manual_seed(seed+30000)
                history=[];best=None;order=hashlib.sha256();started=time.perf_counter()
                meta={'month':month,'seed':seed,'arm':arm,'protocol_sha256':digest(O/'protocol.json'),'initial_state_sha256':statehash(m),'base_initial_state_sha256':statehash(m,True),'train_ids_sha256':arrayhash(tr['id']),'train_labels_sha256':arrayhash(tr['y']),'val_ids_sha256':arrayhash(val['id']),'train_ppi_sha256':arrayhash(tr['X']),'train_types_sha256':arrayhash(T),'val_types_sha256':arrayhash(V),'parameters':sum(v.numel() for v in m.parameters()),'device':device}
                assert meta['train_ppi_sha256']==old['train_input_sha256'];dump(folder/'start.json',meta)
                for epoch in range(p['epochs']):
                    m.train();perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch));order.update(perm.numpy().tobytes());loss_sum=torch.zeros((),device=device)
                    for ix in perm.to(device).split(p['batch_size']):
                        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[ix],t[ix]),y[ix]);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True);opt.step();sched.step();loss_sum+=loss.detach()*len(ix)
                    logits=infer(m,val['X'],V,device);vm=metric(val['y'],logits.argmax(1).numpy());ce=float(F.cross_entropy(logits,torch.tensor(val['y'],dtype=torch.long)))
                    rec={'epoch':epoch+1,'train_loss':float(loss_sum.detach().cpu())/len(y),'val_f1':vm['macro_f1'],'val_ce':ce,'seconds':time.perf_counter()-started};history.append(rec);key=(vm['macro_f1'],-ce,-epoch)
                    if best is None or key>best:
                        best=key;torch.save({'model':{n:v.detach().cpu() for n,v in m.state_dict().items()},'epoch':epoch+1,'meta':meta},folder/'best.pt')
                    dump(folder/'history.json',history);dump(O/'status.json',{'phase':'train','month':month,'seed':seed,'arm':arm,**rec})
                    if (epoch+1)%25==0:print(json.dumps({'month':month,'seed':seed,'arm':arm,**rec}),flush=True)
                assert all(torch.equal(bn[n],b.detach().cpu()) for n,b in m.named_buffers() if n in bn)
                assert order.hexdigest()==old['batch_order_sha256'] and total==old['updates']
                meta.update(epochs_completed=p['epochs'],updates=total,batch_order_sha256=order.hexdigest(),best_epoch=int(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['epoch']),best_validation_f1=best[0],best_sha256=digest(folder/'best.pt'),seconds=time.perf_counter()-started,type_weight_norm=float(m.type_embedding.weight.detach().norm().cpu()))
                dump(folder/'done.json',meta);del m,x,t,y,opt,sched
                if device=='mps':torch.mps.empty_cache()
    dump(O/'baselines.json',references)
    dump(O/'training_complete.json',{'protocol_sha256':digest(O/'protocol.json'),'new_fits':len(list((O/'fits').glob('*/done.json'))),'reused_raw_fits':len(references),'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

def evaluate(p,device):
    complete=json.loads((O/'training_complete.json').read_text())
    assert complete['new_fits']==20 and complete['reused_raw_fits']==10 and complete['protocol_sha256']==digest(O/'protocol.json')
    man=json.loads((O/'prepared/manifest.json').read_text());(O/'evaluation').mkdir(exist_ok=True);result=[]
    for source,target in p['evaluations']:
        ev=load_data(f'eval_{target}.npz',man);val=load_data(f'val_{source}.npz',man);y=ev['y'];date,days=np.unique(ev['day'],return_inverse=True)
        early=np.any((ev['qp']&2!=0)&(ev['X'][:,1]!=0),axis=1)
        for seed in p['seeds']:
            tr=load_data(f'train_{source}_s{seed}.npz',man);assert not np.intersect1d(ev['id'],np.r_[tr['id'],val['id']]).size
            common=~overlap(ev['X'],np.concatenate([tr['X'],val['X']]))
            tr_early=np.any((tr['qp']&2!=0)&(tr['X'][:,1]!=0),axis=1)
            majority=np.array([tr_early[tr['y']==c].mean()>=.5 for c in range(20)])
            minority=early!=majority[y]
            masks={'all':np.ones(len(y),bool),'common_unseen':common,'observed_0rtt':early,'no_observed_0rtt':~early,'source_minority_type':minority,'source_majority_type':~minority}
            for arm in p['arms']:
                name=f'{source}_{target}_{seed}_{arm}';path=O/f'evaluation/{name}.json'
                if path.exists():result.append(json.loads(path.read_text()));continue
                folder=(PREVIOUS if arm=='raw' else O)/f'fits/{source}_{seed}_{arm}'
                done=json.loads((folder/'done.json').read_text());assert digest(folder/'best.pt')==done['best_sha256']
                m=Teacher(R/p['pretrained_checkpoint'],seed).to(device);state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['model']
                if arm=='raw':
                    missing=m.load_state_dict(state,strict=False);assert missing.missing_keys==['type_embedding.weight'] and not missing.unexpected_keys
                else:m.load_state_dict(state,strict=True)
                T=type_features(ev['X'],ev['qp'],arm,seed,target*10+3);started=time.perf_counter();logits=infer(m,ev['X'],T,device);pred=logits.argmax(1).numpy().astype(np.int64)
                dc=np.bincount(days*400+y*20+pred,minlength=len(date)*400).reshape(len(date),20,20)
                np.savez_compressed(O/f'evaluation/{name}_pred.npz',id=ev['id'],y=y,pred=pred,common_unseen=common,observed_0rtt=early,source_minority_type=minority,dates=date,day_confusion=dc)
                row={'train_month':source,'test_month':target,'seed':seed,'arm':arm,'best_sha256':done['best_sha256'],'best_epoch':done['best_epoch'],'protocol_sha256':digest(O/'protocol.json'),'eval_artifact_sha256':man['artifacts'][f'eval_{target}.npz'],'type_array_sha256':arrayhash(T),'prediction_sha256':digest(O/f'evaluation/{name}_pred.npz'),'prediction_seconds':time.perf_counter()-started,'scores':{k:metric(y[v],pred[v]) for k,v in masks.items()}}
                if source==202501 and target==202504 and arm=='raw':
                    previous=np.load(PREVIOUS/f'evaluation/{source}_{seed}_raw_pred.npz');assert np.array_equal(ev['id'],previous['id']);assert np.array_equal(pred,previous['pred']);row['previous_raw_predictions_exact']=True
                dump(path,row);result.append(row);dump(O/'status.json',{'phase':'eval','source':source,'target':target,'seed':seed,'arm':arm,'f1':row['scores']['all']['macro_f1']});print('EVAL',source,target,seed,arm,row['scores']['all']['macro_f1'],flush=True)
                del m,T,logits
                if device=='mps':torch.mps.empty_cache()
    dump(O/'results.json',{'protocol_sha256':digest(O/'protocol.json'),'results':result})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['train','eval']);ap.add_argument('--device',default='mps');args=ap.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=json.loads((O/'protocol.json').read_text())
    assert digest(O/'prepared/manifest.json')==p['manifest_sha256']
    for tag,entry in p['baseline_checkpoints'].items():
        assert digest(PREVIOUS/f'fits/{tag}_raw/best.pt')==entry['best_sha256']
        assert digest(PREVIOUS/f'fits/{tag}_raw/done.json')==entry['done_sha256']
    for f,h in p['code_sha256'].items():assert digest(O/f)==h,f
    assert args.device!='mps' or torch.backends.mps.is_available()
    train(p,args.device) if args.phase=='train' else evaluate(p,args.device)
if __name__=='__main__':main()
