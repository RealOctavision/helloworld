"""53-service models using packet direction, size, timing and 37 whole-flow statistics."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
DATA=EXP/"2026-11-18_final_headtohead"
BUNDLE=EXP/"2026-11-15_weak8_colab/model_bundle"
SMALL=EXP/"2026-11-15_student_distill53"
sys.path.insert(0,str(BUNDLE))
from inference_api import Predictor
from features import stats69
from context_model import forward_neural
from core import setup
sys.path.append(str(SMALL))
from common import Student

def old_student():
    ck=torch.load(SMALL/"runs/s235k_kd_ens_T2_large_96k_no_ipt_s815/best.pt",weights_only=True,map_location="cpu")
    cfg=ck["config"]
    m=Student(tuple(map(int,cfg["channels"].split(","))),cfg["hidden"],cfg["seed"],cfg["arm"])
    m.load_state_dict(ck["state"])
    return m.eval()

@torch.inference_mode()
def teacher_scores(t,x,s):
    import xgboost as xgb
    neural=forward_neural(t.cnn,torch.from_numpy(x.astype("f4",copy=False)),s).numpy()
    tree=t.tree.predict(xgb.DMatrix(stats69(s,"with_ipt"),nthread=2),output_margin=True)
    group=np.searchsorted(t.bounds,(x[:,1]!=0).sum(1))
    return ((1-t.weight)*neural+t.weight*tree+t.bias[group]).astype("f4")

def turns(x):
    """Two views: group adjacent transfers after ignoring sizes below 96 or 256 bytes."""
    size=x[:,2].astype('f4'); sign=x[:,1]
    out=[]
    for threshold in (96,256):
        active=(size>=threshold)&(sign!=0)
        indices=np.arange(30)[None,:]+1
        last=np.maximum.accumulate(np.where(active,indices,0),axis=1)
        prev=np.pad(last[:,:-1],((0,0),(1,0)))
        prev_sign=np.take_along_axis(sign,np.maximum(prev-1,0),axis=1)
        begin=active&((prev==0)|(sign!=prev_sign))
        group=begin.cumsum(1)-1
        for i in range(8):
            mask=active&(group==i); count=mask.sum(1)
            volume=(size*mask).sum(1); direction=(sign*mask).sum(1)/np.maximum(count,1)
            largest=np.where(mask,size,0).max(1)
            out.extend([direction*np.log1p(volume)/10,np.log1p(count)/3,largest/1500])
    return np.column_stack(out).astype('f4')

def basic(x,s):
    return np.column_stack([stats69(s,"with_ipt"),np.log1p(x[:,0].clip(0))/10]).astype('f4')

def packet_parts(m,x):
    h=m.features(torch.as_tensor(x,dtype=torch.float32))
    return h,m.head(h)

def make_head(width):
    m=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,160),nn.GELU(),nn.Linear(160,53))
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m
