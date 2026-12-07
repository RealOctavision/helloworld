"""Shared pieces for the 53-class student distillation probe.

Reuses data, splits, metric and decision calibration of 2026-11-15_overnight53_local
without touching that campaign's files. Test split is never read here.
"""
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'2026-11-15_overnight53_local'
sys.path.insert(0,str(BASE))
import json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import core
from core import StableGeM,metric,infer,calibration,dump,setup,C,DATA
from cesnet_models.architectures.multimodal_cesnet_enhanced import Multimodal_CESNET_Enhanced

TEACHERS=dict(no_ipt=[('runs/public_trainbn_mlp_medium30k_no_ipt_s815',.75),('runs/graph_medium10k_no_ipt_s815',.25)],
              with_ipt=[('runs/public_trainbn_mlp_medium30k_with_ipt_s815',.75),('runs/graph_medium10k_no_ipt_s815',.25)])

class Student(nn.Module):
    """Same block design as the teacher CNN, narrower channels, small MLP readout."""
    def __init__(self,channels=(64,96,128,160),hidden=96,seed=815,arm='no_ipt',drop=.1):
        super().__init__();torch.manual_seed(seed+10000)
        self.backbone=Multimodal_CESNET_Enhanced(cnn_ppi_channels=tuple(channels),use_mlp_shared=False,cnn_ppi_blocks_dropout=drop)
        self.backbone.cnn_ppi_global_pool[0]=StableGeM(self.backbone.cnn_ppi_global_pool[0])
        self.arm=arm;w=channels[-1];torch.manual_seed(seed+20000)
        self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,hidden),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden,C))
    def features(self,x):
        if self.arm=='no_ipt':x=x.clone();x[:,0]=0
        return self.backbone.forward_features(x,None)
    def forward(self,x):return self.head(self.features(x))

def count(m):return sum(p.numel() for p in m.parameters())
