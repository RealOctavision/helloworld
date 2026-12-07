"""Controlled one-center versus four-center residual classification head.

SoftTriple-inspired soft assignment, not a reproduction of its full loss.
Same frozen starting checkpoint, train rows, batches, update count and loss;
the number of class prototypes is the manipulated factor. All CNN weights
are fine-tuned. Confirmation is never read.
"""
from pathlib import Path
import argparse,json,time,math,hashlib
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from core import Classifier,metric,calibration,setup,dump
from experiment import load,probe,screen
H=Path(__file__).resolve().parent;C=53
class PrototypeClassifier(nn.Module):
    def __init__(self,arm,k,seed=6815):
        super().__init__();ck=torch.load(H/'assets'/f'position_{arm}.pt',weights_only=True,map_location='cpu');c=ck['config']
        self.base=Classifier(c['seed'],arm,'position','scratch',c['bn_mode']);self.base.load_state_dict(ck['state'])
        self.k=k;self.arm=arm
        w=F.normalize(self.base.head[-1].weight.detach(),dim=1)[:,None].repeat(1,k,1)
        rng=torch.Generator().manual_seed(seed)
        if k>1:w[:,1:]+=torch.randn((C,k-1,256),generator=rng)*.01
        self.centers=nn.Parameter(w)
    def forward(self,x,aux=False):
        z=self.base.features(x)
        for i in range(4):z=self.base.head[i](z)
        ordinary=self.base.head[-1](z)
        similarities=torch.einsum('bd,ckd->bck',F.normalize(z,dim=1),F.normalize(self.centers,dim=-1))
        proto=20*(F.softmax(similarities/.1,dim=-1)*similarities).sum(-1)
        scores=ordinary+.25*proto
        return (scores,proto) if aux else scores
@torch.inference_mode()
def infer(m,d,ix):
    m.eval();z=np.empty((len(ix),C),'f4')
    for lo in range(0,len(ix),1024):z[lo:lo+1024]=m(torch.as_tensor(np.array(d['X'][ix[lo:lo+1024]],dtype='f4'),device='cuda')).cpu().numpy()
    return z
@torch.inference_mode()
def initialize_centers(m,x,buckets,seed):
    """Same labeled train sample for K1/K4; spherical Lloyd initialization."""
    rng=np.random.default_rng(seed+17);rows=np.concatenate([rng.choice(b,min(512,len(b)),replace=False) for b in buckets]);m.eval();vectors=[]
    for lo in range(0,len(rows),1024):
        z=m.base.features(torch.as_tensor(x[rows[lo:lo+1024]],device='cuda'))
        for i in range(4):z=m.base.head[i](z)
        vectors.append(F.normalize(z,dim=1).cpu().numpy())
    bank=np.concatenate(vectors);offset=0;centers=[]
    unit=lambda v:v/max(float(np.linalg.norm(v)),1e-12)
    for bucket in buckets:
        n=min(512,len(bucket));a=bank[offset:offset+n];offset+=n;cs=[unit(a.mean(0))]
        while len(cs)<m.k:cs.append(a[np.argmin((a@np.stack(cs).T).max(1))].copy())
        cs=np.stack(cs)
        for iteration in range(8):
            assignment=(a@cs.T).argmax(1)
            cs=np.stack([unit(a[assignment==j].mean(0)) if (assignment==j).any() else cs[j] for j in range(m.k)])
        centers.append(cs)
    center_array=np.stack(centers);assert np.isfinite(center_array).all();m.centers.copy_(torch.as_tensor(center_array,device='cuda'))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--centers',type=int,choices=[1,4],required=True);p.add_argument('--steps',type=int,default=8000);a=p.parse_args();assert torch.cuda.is_available();setup(2)
    seed=6815;name=f'prototype{a.centers}_{a.arm}';out=H/'runs'/name;out.mkdir(parents=True,exist_ok=True);assert not (out/'complete.json').exists();start=time.monotonic()
    d=load('train');ix=np.load(H/'data/train/cap30000.npy');x=np.array(d['X'][ix],dtype='f4');y=np.array(d['y'][ix],dtype='i8');buckets=[np.flatnonzero(y==c) for c in range(C)]
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=np.array(cal['y'][ci]);vy=np.array(val['y'][vi]);prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
    m=PrototypeClassifier(a.arm,a.centers,seed).cuda();init_rows=initialize_centers(m,x,buckets,seed);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW([{'params':m.base.parameters(),'lr':5e-5,'initial_lr':5e-5},{'params':[m.centers],'lr':5e-4,'initial_lr':5e-4}],weight_decay=.01)
    dump(out/'protocol.json',dict(**vars(a),seed=seed,train_rows=len(ix),train_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix],dtype='<i8').tobytes()).hexdigest(),starting_checkpoint_sha256=hashlib.file_digest((H/'assets'/f'position_{a.arm}.pt').open('rb'),'sha256').hexdigest(),batch=128,base_lr=5e-5,centers_lr=5e-4,parameters=sum(p.numel() for p in m.parameters()),loss='CE(base+.25*prototype,y)+.1*CE(prototype-.2*onehot(y),y)',gamma=.1,scale=20,initialization='8 spherical Lloyd iterations on same up-to512 labeled training examples per class',initialization_rows=len(init_rows),initialization_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix[init_rows]],dtype='<i8').tobytes()).hexdigest(),extra_training=True,confirmation_accessed=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    best=-1;orderhash=hashlib.sha256();history=[]
    for step in range(1,a.steps+1):
        m.train();labels=rng.choice(C,128);u=rng.random(128);rows=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);orderhash.update(ix[rows].tobytes())
        xx=torch.as_tensor(x[rows],device='cuda');yy=torch.as_tensor(y[rows],device='cuda');lrscale=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/a.steps))/2)
        for group in opt.param_groups:group['lr']=group['initial_lr']*lrscale
        opt.zero_grad(set_to_none=True);scores,proto=m(xx,aux=True);loss=F.cross_entropy(scores,yy)+.1*F.cross_entropy(proto-.2*F.one_hot(yy,C),yy);loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%500==0:
            assert torch.isfinite(loss) and torch.isfinite(norm);print('PROTOTYPE_TRAIN',name,step,float(loss),round(time.monotonic()-start,1),flush=True)
        if step%4000==0 or step==a.steps:
            cz=infer(m,cal,ci);vz=infer(m,val,vi);cor=calibration(cz,cy,prior,np.full(C,1/C));score=metric(vy,(vz+np.array(cor['bias'])).argmax(1))['macro_f1'];history.append(dict(step=step,macro_f1=score));print('PROTOTYPE_VALID',name,step,100*score,flush=True)
            if score>best:
                best=score;torch.save(dict(state={k:v.detach().cpu() for k,v in m.state_dict().items()},arm=a.arm,centers=a.centers,step=step,seed=seed),out/'model.pt');np.save(out/'calibration_probe.npy',cz);np.save(out/'selection_probe.npy',vz)
    selected=screen(np.load(out/'calibration_probe.npy'),np.load(out/'selection_probe.npy'),cy,vy,prior)
    dump(out/'complete.json',dict(selected=selected,history=history,batch_order_sha256=orderhash.hexdigest(),elapsed=time.monotonic()-start,confirmation_accessed=False));print('PROTOTYPE_DONE',name,100*selected['macro_f1'],flush=True)
if __name__=='__main__':main()
