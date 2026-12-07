"""Existing pooled448 M2 architecture; stable algebraic GeM in every arm."""
import math
import torch
from torch import nn
from cesnet_models.models import model_30pktTCNET_256
class StableGeM(nn.Module):
 def __init__(self,original):
  super().__init__();self.p=original.p;self.eps=original.eps;self.output_size=original.output_size;assert self.output_size==1
 def forward(self,x):return ((torch.logsumexp(x.clamp(min=self.eps).log()*self.p,dim=-1,keepdim=True)-math.log(x.shape[-1]))/self.p).exp()
class Teacher(nn.Module):
 def __init__(self,checkpoint,seed):
  super().__init__();torch.manual_seed(seed+10000);wrapper=model_30pktTCNET_256(weights=None);state=torch.load(checkpoint,map_location='cpu',weights_only=True);state.pop('arcface_module.W',None);wrapper.load_state_dict(state,strict=True);self.backbone=wrapper.backbone_model;self.backbone.save_psizes_hist=False;self.backbone.mlp_shared=nn.Identity();self.backbone.use_mlp_shared=False;self.head=nn.Linear(448,20);torch.manual_seed(seed+20000);self.head.reset_parameters();self.backbone.cnn_ppi_global_pool[0]=StableGeM(self.backbone.cnn_ppi_global_pool[0]);assert sum(p.numel() for p in self.parameters())==695593
 def train(self,mode=True):
  super().train(mode)
  if mode:
   for m in self.backbone.modules():
    if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
  return self
 def forward(self,x):return self.head(self.backbone.forward_features(x,None))
