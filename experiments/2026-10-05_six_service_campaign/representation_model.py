"""Compact CNN with the official discrete packet representation as an ablation."""
import torch
from torch import nn
from torch.nn import functional as F
from models import Teacher


class EmbeddedStudent(nn.Module):
    def __init__(self,pretrained_embeddings=False,feature_kd=False):
        super().__init__()
        self.size_embedding=nn.Embedding(1501,20,padding_idx=0)
        self.ipt_embedding=nn.Embedding(200,10,padding_idx=0)
        self.blocks=nn.ModuleList([nn.Conv1d(a,b,k,padding=k//2) for a,b,k in [(32,32,5),(32,64,3),(64,64,3)]])
        self.feature_size=64;self.head=nn.Linear(64,6)
        self.projector=nn.Linear(64,256,bias=False) if feature_kd else None
        # Reference construction must not perturb the common CNN/head RNG.
        with torch.random.fork_rng(devices=[]):
            reference=Teacher(pretrained=True).embedding.backbone_model
            self.register_buffer('ipt_bins',reference.ipt_bins.clone())
            if pretrained_embeddings:
                with torch.no_grad():
                    self.size_embedding.weight.copy_(reference.packet_size_nn_embedding.weight)
                    self.ipt_embedding.weight.copy_(reference.packet_ipt_nn_embedding.weight)

    def packet_embedding(self,x):
        size=self.size_embedding(x[:,2].long())
        ipt=self.ipt_embedding(torch.bucketize(x[:,0].contiguous(),self.ipt_bins))
        direction=torch.stack([(x[:,1]>0).to(x.dtype),(x[:,1]<0).to(x.dtype)],dim=-1)
        return torch.cat([ipt,direction,size],dim=-1).transpose(1,2)

    def forward(self,x,return_features=False):
        mask=(x[:,1:2]!=0).to(x.dtype);h=self.packet_embedding(x)
        for block in self.blocks:h=F.relu(block(h))*mask
        f=h.sum(-1)/mask.sum(-1).clamp_min(1);z=self.head(f)
        return (z,f) if return_features else z
