"""Four-stage teacher-shaped classifier storing only low-rank residual weights."""
import math

import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = (32,192,256,384,448)
INNER = (48,64,96,112)
KERNEL = (7,7,5,3)


def layers():
    for block in range(4):
        cin, cout = CHANNELS[block:block+2]
        mid=INNER[block]
        yield f"b{block}_skip",cin,cout,1
        yield f"b{block}_one",cin,mid,1
        yield f"b{block}_wide",mid,mid,KERNEL[block]
        yield f"b{block}_out",mid,cout,1


def window(x,k):
    if k==1: return x
    padded=F.pad(x,(0,0,k//2,k//2))
    return torch.cat([padded[:,i:i+x.size(1)] for i in range(k)],dim=-1)


class Pair(nn.Module):
    def __init__(self,cin,cout,k,rank):
        super().__init__()
        self.k=k
        self.first=nn.Linear(cin*k,rank,bias=False)
        self.last=nn.Linear(rank,cout,bias=True)
    def forward(self,x):
        return self.last(self.first(window(x,self.k)))


class CompactTC(nn.Module):
    def __init__(self,ranks,ipt_count):
        super().__init__()
        self.ranks=dict(ranks)
        self.packet_size=nn.Embedding(1501,10,padding_idx=0)
        self.size_up=nn.Linear(10,20,bias=False)
        self.packet_ipt=nn.Embedding(200,10,padding_idx=0)
        self.register_buffer("ipt_bins",torch.zeros(ipt_count))
        self.parts=nn.ModuleDict({n:Pair(i,o,k,ranks[n]) for n,i,o,k in layers()})
        self.p=nn.Parameter(torch.tensor(3.))
        self.head=nn.Linear(448,20)
    def embed(self,x):
        ipt = self.packet_ipt(torch.bucketize(x[:,0].contiguous(),self.ipt_bins))
        direction=x[:,1,:,None]
        size=self.size_up(self.packet_size(x[:,2].long()))
        return torch.cat((ipt,(direction>0).float(),(direction<0).float(),size),dim=-1)
    def forward(self,x):
        h=self.embed(x)
        for i in range(4):
            skip=self.parts[f"b{i}_skip"](h)
            v=F.relu(self.parts[f"b{i}_one"](h))
            v=F.relu(self.parts[f"b{i}_wide"](v))
            h=F.relu(skip+self.parts[f"b{i}_out"](v))
        p=self.p.clamp(.5,16)
        t=h.clamp_min(1e-6).log()*p
        pooled=torch.exp((torch.logsumexp(t,dim=1)-math.log(h.size(1)))/p)
        return self.head(pooled)


def load_compact(path):
    s=torch.load(path,map_location="cpu",weights_only=True)
    m=CompactTC(s["ranks"],len(s["model"]["ipt_bins"]))
    m.load_state_dict(s["model"],strict=True)
    if sum(p.numel() for p in m.parameters())>139118: raise ValueError("Above budget")
    return m.eval()
