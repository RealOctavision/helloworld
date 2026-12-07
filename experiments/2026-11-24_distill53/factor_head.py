"""Reduce the dominant 1792×2048 classifier using PCA of its training preactivations."""
import time
import numpy as np
import torch
from torch import nn
from data import HERE,CACHE,FlowSet,dump
from network import DomainBase,Residual
from fit import macro,pattern
from serve import configure

def decomposition(base):
    layer=base.base.head[1]
    count=0
    sums=torch.zeros(layer.out_features,dtype=torch.float64)
    gram=torch.zeros(layer.out_features,layer.out_features,dtype=torch.float64)
    for k in ['train','trainplus','spare','fresh11k']:
        d=FlowSet(k)
        rows=np.load(CACHE/f'{k}_rows.npy')[::20]
        for b in np.array_split(rows,max(1,len(rows)//256)):
            x=torch.tensor(d.x[d.original(b)],dtype=torch.float32)
            hidden=layer(base.base.head[0](base.base.features(x)))
            sums+=hidden.sum(0,dtype=torch.float64)
            gram+=(hidden.T@hidden).double()
            count+=len(x)
    mean=sums/count
    spectrum,vec=torch.linalg.eigh(gram/count-torch.outer(mean,mean))
    return mean.float(),vec.flip(1).float(),spectrum.flip(0),count

def factor(layer,mean,vec,rank):
    basis=vec[:,:rank].contiguous()
    left=nn.Linear(layer.in_features,rank,bias=False)
    right=nn.Linear(rank,layer.out_features)
    left.weight.copy_(basis.T@layer.weight)
    right.weight.copy_(basis)
    right.bias.copy_(mean+basis@(basis.T@(layer.bias-mean)))
    return nn.Sequential(left,right)

@torch.inference_mode()
def main():
    configure(2)
    base=DomainBase(1).eval().networks[0]
    head=base.base.head
    mean,vec,spectrum,n=decomposition(base)
    ranks=(128,256,512,896)
    factors={r:factor(head[1],mean,vec,r).eval() for r in ranks}
    ds=FlowSet('valid')
    ck=torch.load(CACHE/'g1_head.pt',weights_only=True)
    small=Residual(ck['width']).eval();small.load_state_dict(ck['head'])
    z=np.load(CACHE/'valid_g1.npy',mmap_mode='r')
    aux=np.load(CACHE/'valid_aux.npy',mmap_mode='r')
    probs={r:[] for r in (0,*ranks)}
    truths=[]
    for b in np.array_split(np.arange(len(ds.y)),480):
        xx=ds.x[ds.original(b)]
        keep=pattern(xx)%2!=0
        b=b[keep];xx=xx[keep]
        x=torch.tensor(xx,dtype=torch.float32)
        h=head[0](base.base.features(x))
        original=head[2:](head[1](h))
        zz=torch.tensor(z[b]);a=torch.tensor(aux[b])
        truths.append(ds.y[b])
        for rank in probs:
            new=zz if rank==0 else zz+.75*(head[2:](factors[rank](h))-original)
            pred=(new+ck['mix']*small(new,a)+ck['bias']).argmax(1)
            probs[rank].append(pred.numpy())
    truth=np.concatenate(truths)
    scores={r:macro(truth,np.concatenate(v)) for r,v in probs.items()}
    candidates=[r for r in ranks if scores[r]>=scores[0]-.0015]
    selected=min(candidates) if candidates else None
    if selected:
        torch.save(dict(rank=selected,state=factors[selected].state_dict()),CACHE/'g1_factor.pt')
    dump(HERE/'factor_selection.json',dict(training_rows=n,selection_rows=len(truth),
         allowed_loss_pp=.15,scores=scores,retained_variance={r:float(spectrum[:r].sum()/spectrum.sum()) for r in ranks},selected=selected))
    print('ranks',scores,'selected',selected,flush=True)
if __name__=='__main__':main()
