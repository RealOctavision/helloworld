"""Colab-only matched16k joint context extension of the existing positionCNN."""
from pathlib import Path
import argparse,json,time,math,hashlib,shutil
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from core import setup,dump
from experiment import load,probe
from sampling import choose
from context_model import ContextClassifier
from features import features
H=Path(__file__).resolve().parent
@torch.inference_mode()
def infer(m,d,ix):
    m.eval();z=np.empty((len(ix),53),'f4')
    for lo in range(0,len(ix),1024):
        i=ix[lo:lo+1024];f=features(None,d['s'][i],m.arm,m.scope,d['q'][i] if m.scope in ['visible','events_full'] else None,d['e'][i] if m.scope.startswith('events_') else None)
        z[lo:lo+len(i)]=m(torch.as_tensor(np.array(d['X'][i],dtype='f4'),device='cuda'),torch.as_tensor(f,device='cuda')).cpu().numpy()
    return z
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--scope',choices=['stats','visible','events_first30','events_full'],required=True);a=p.parse_args()
    assert torch.cuda.is_available() and not (H/'frozen.json').exists();setup(2)
    seed=8916;steps=16000;kind='context_'+a.scope;name=kind+'_'+a.arm;out=H/'runs'/name;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'complete.json').exists();t=time.monotonic()
    d=load('train_augmented');ix=np.load(H/'data/train_augmented/all.npy');x=np.asarray(d['X'][ix],dtype='f4');y=np.array(d['y'][ix],dtype='i8')
    f=features(None,d['s'][ix],a.arm,a.scope,d['q'][ix] if a.scope in ['visible','events_full'] else None,d['e'][ix] if a.scope.startswith('events_') else None);buckets=[np.flatnonzero(y==c) for c in range(53)]
    prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum();q=np.sqrt(prior)/np.sqrt(prior).sum()
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val)
    cp=H/'assets'/f'position_{a.arm}.pt';ck=torch.load(cp,map_location='cpu',weights_only=True);config={**ck['config'],'context_scope':a.scope,'context_seed':seed}
    m=ContextClassifier(config,a.arm).cuda();m.base.load_state_dict(ck['state'],strict=True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    extra=list(m.packet.parameters())+list(m.metadata.parameters())+list(m.residual.parameters())
    opt=torch.optim.AdamW([dict(params=m.base.parameters(),lr=5e-5),dict(params=extra,lr=5e-4)],weight_decay=.01)
    dump(out/'protocol.json',dict(arm=a.arm,scope=a.scope,learner='joint_neural',pool='train_augmented',seed=seed,steps=steps,batch=128,lr=5e-5,context_lr=5e-4,weight_decay=.01,sampling='sqrt',sample_prior=q.tolist(),fixed_final=True,train_rows=len(ix),train_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix],dtype='<i8').tobytes()).hexdigest(),starting_checkpoint_sha256=hashlib.file_digest(cp.open('rb'),'sha256').hexdigest(),source_sha256={s:hashlib.sha256((H/s).read_bytes()).hexdigest() for s in ['context_model.py','context_train.py']},confirmation_accessed=False))
    order=hashlib.sha256();labels_hash=hashlib.sha256()
    for step in range(1,steps+1):
        m.train();labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);labels_hash.update(labels.tobytes());u=rng.random(128)
        rows=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);order.update(ix[rows].tobytes())
        rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        for pg,base_lr in zip(opt.param_groups,[5e-5,5e-4]):pg['lr']=base_lr*rate
        opt.zero_grad(set_to_none=True)
        z=m(torch.as_tensor(x[rows],device='cuda'),torch.as_tensor(f[rows],device='cuda'));loss=F.cross_entropy(z,torch.as_tensor(y[rows],device='cuda'));loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%1000==0:
            assert torch.isfinite(loss) and torch.isfinite(norm);print('CONTEXT_TRAIN',name,step,float(loss.detach()),round(time.monotonic()-t,1),flush=True)
    control=json.loads((H/'runs'/f'expanded_data_{a.arm}/complete.json').read_text())
    assert order.hexdigest()==control['batch_order_sha256'] and labels_hash.hexdigest()==control['label_order_sha256']
    torch.save(dict(config=config,state={k:v.detach().cpu() for k,v in m.state_dict().items()}),out/'model.pt')
    cz=infer(m,cal,ci);vz=infer(m,val,vi);np.save(out/'calibration_probe.npy',cz);np.save(out/'selection_probe.npy',vz)
    selected=choose(cz,vz,cal['y'][ci],val['y'][vi],prior,q);selected.update(cnn=kind,tree_weight=0.)
    shutil.copy2(out/'model.pt',H/'assets'/f'{kind}_{a.arm}.pt')
    dump(out/'screen.json',dict(selected=selected,candidates=[selected]))
    dump(out/'complete.json',dict(selected=selected,batch_order_sha256=order.hexdigest(),label_order_sha256=labels_hash.hexdigest(),elapsed=time.monotonic()-t,confirmation_accessed=False))
    print('CONTEXT_DONE',name,selected['macro_f1']*100,flush=True)
if __name__=='__main__':main()
