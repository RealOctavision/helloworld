"""Distillation backbones and features. Only inference inputs reach the student."""
import json
import os
import sys
import torch
from torch import nn
from data import DOMAIN, OLD, CLASSES

os.environ['GROUPS']='1'
sys.path.insert(0,str(DOMAIN))
from context_model import ContextClassifier
sys.path.insert(0,str(OLD))
from predict import AppClassifier

def stats69(s):
    parts=[s[:,:4].log1p()/10]
    for col in (4,12,21,29):
        if col==21:
            parts.append(s[:,20:21].log1p()/10)
        h=s[:,col:col+8]
        parts.extend((h/h.sum(1,keepdim=True).clamp_min(1),h.log1p()/10))
    return torch.cat(parts,1)

def auxiliary(x, features, header, events, tls):
    # header already contains only the eight allowed columns. Versions stay exact as int64.
    size=x[:,2]
    direction=x[:,1]
    version=header[:,:2]
    v=torch.cat([(version==k).float() for k in (0,1,0x6b3343cf,0xff00001d)],1)
    rest=header[:,2:].float().clamp_min(0).log1p()/4
    return torch.cat([features,size*direction/1500,direction,x[:,0].log1p()/10,
                      v,rest,(events==128).float(),(events==1).float(),
                      (events==2).float(),(events==4).float(),tls[:,:21],tls[:,21:]/21],1)

def input_tensors(x,s,h,e,t):
    import numpy as np
    # The exporter-derived multiplexing flag (column 4) never enters the network.
    return tuple(torch.from_numpy(np.array(a,dtype=dt,order='C',copy=True)) for a,dt in
                 ((x,'f4'),(s,'f4'),(h[:,[0,1,2,3,5,6,7,8]],'i8'),(e,'f4'),(t,'f4')))

def old_model(kind):
    obj=AppClassifier(OLD/'deploy'/f'{kind}.quicmodel')
    assert obj.classes==CLASSES
    return obj.net

class DomainBase(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.networks=nn.ModuleList()
        biases=[]
        config=json.loads((DOMAIN/'protocol.json').read_text())['base']
        for seed in range(815,815+count):
            root=DOMAIN/'results'/f'g{seed}'
            m=ContextClassifier(dict(config,context_scope='stats',context_seed=seed,num_class=53),'with_ipt')
            m.load_state_dict(torch.load(root/'joint.pt',map_location='cpu',weights_only=True))
            self.networks.append(m.eval())
            biases.append(torch.tensor(json.loads((root/'frozen.json').read_text())['bias'],dtype=torch.float32))
        self.register_buffer('bias',torch.stack(biases).mean(0))
        self.register_buffer('bounds',torch.tensor([8,16,29]))
        small=old_model('accurate')
        self.forest=small.forest
        self.register_buffer('knots',small.knots.clone())

    def forward(self,x,s):
        f=stats69(s)
        codes=torch.searchsorted(self.knots,f.T.contiguous(),right=True).T
        tree=self.forest(codes,f)
        neural=self.networks[0](x,f)
        for m in self.networks[1:]:
            neural=neural+m(x,f)
        bias=self.bias[torch.bucketize((x[:,1]!=0).sum(1),self.bounds)]
        return (.75/len(self.networks))*neural+.25*tree+bias

class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(width,384),nn.LayerNorm(384),nn.SiLU(),
                                  nn.Linear(384,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,53))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,base,aux):
        relative=(base-base.amax(1,keepdim=True)).clamp(-30,0)/6
        return self.layers(torch.cat([relative,aux],1))

class Student(nn.Module):
    def __init__(self,base,head,scale,bias):
        super().__init__()
        self.base=base
        self.head=head
        self.scale=scale
        self.register_buffer('bias',bias)
    def base_scores(self,x,s):
        return self.base(x,s)

    def with_base(self,x,s,h,e,t):
        z=self.base_scores(x,s)
        a=auxiliary(x,stats69(s),h,e,t)
        return z+self.scale*self.head(z,a)+self.bias,z

    def forward(self,x,s,h,e,t):
        return self.with_base(x,s,h,e,t)[0]
