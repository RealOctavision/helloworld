"""Published complete embedding teacher and matched compact student controls."""
import ast
from enum import Enum,auto
import hashlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cesnet_models.models import Model_30pktTCNET_256_Weights,model_30pktTCNET_256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CHECKPOINT=ROOT/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
CHECKPOINT_SHA='dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
spec=importlib.util.spec_from_file_location('existing_stable_gem',ROOT/'experiments/2026-10-04_large_teacher/local_MPS/model.py')
stable=importlib.util.module_from_spec(spec);spec.loader.exec_module(stable)


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def parameter_digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare_inputs(raw):
    return torch.from_numpy(np.ascontiguousarray(Model_30pktTCNET_256_Weights.DEFAULT.transforms['ppi_transform'](raw.copy()),dtype=np.float32))


class Teacher(nn.Module):
    def __init__(self,pretrained=True,freeze_bn=True,neck=True):
        super().__init__()
        self.embedding=model_30pktTCNET_256(weights=None)
        if pretrained:
            if digest(CHECKPOINT)!=CHECKPOINT_SHA:raise ValueError('Public checkpoint changed')
            state=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
            state.pop('arcface_module.W',None)
            self.embedding.load_state_dict(state,strict=True)
            # Exact packet-vector replacement rule in the pinned transfer helper.
            b=self.embedding.backbone_model
            hist=b.psizes_hist.detach().cpu().numpy() if isinstance(b.psizes_hist,torch.Tensor) else np.asarray(b.psizes_hist)
            unseen=set(np.flatnonzero(hist<1).tolist());seen_big=[i for i in range(1250,1501) if i not in unseen]
            with torch.no_grad():
                for i in sorted(unseen):
                    if i<100:b.packet_size_nn_embedding.weight[i].copy_(b.packet_size_nn_embedding.weight[0])
                    elif i>=1250 and seen_big:
                        nearest=min(seen_big,key=lambda j:abs(j-i));b.packet_size_nn_embedding.weight[i].copy_(b.packet_size_nn_embedding.weight[nearest])
        self.embedding.backbone_model.save_psizes_hist=False
        old=self.embedding.backbone_model.cnn_ppi_global_pool[0]
        pool=stable.StableGeM(1,p=3.,learnable_p=True);pool.load_state_dict(old.state_dict(),strict=True)
        pool.p.requires_grad_(False) # The official transfer loop freezes GeM p.
        self.embedding.backbone_model.cnn_ppi_global_pool[0]=pool
        self.neck=neck
        self.head=nn.Linear(256 if neck else 448,6)
        self.head_dropout=nn.Dropout(.35)
        self.freeze_bn=freeze_bn
        if freeze_bn:
            for m in self.embedding.modules():
                if isinstance(m,nn.modules.batchnorm._BatchNorm):m.requires_grad_(False)
        self.train()

    def train(self,mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.embedding.modules():
                if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
        return self

    def forward(self,x,return_features=False):
        f=self.embedding(x) if self.neck else F.normalize(self.embedding.backbone_model.forward_features(x,None),dim=1)
        z=self.head(self.head_dropout(F.normalize(f,dim=1)))
        return (z,f) if return_features else z


class ResidualBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(width,width,3,padding=dilation,dilation=dilation,bias=False),
            nn.BatchNorm1d(width),nn.ReLU(),nn.Conv1d(width,width,3,padding=dilation,dilation=dilation,bias=False),nn.BatchNorm1d(width))
    def forward(self,x):return F.relu(x+self.net(x))


class Student(nn.Module):
    def __init__(self,kind='small',feature_kd=False):
        super().__init__();self.kind=kind
        if kind=='residual':
            self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(3,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU()),
                                      ResidualBlock(64,1),ResidualBlock(64,2),ResidualBlock(64,4)])
            self.feature_size=64
        else:
            widths={'small':[32,64,64],'width4':[128,256,256]}[kind]
            self.blocks=nn.ModuleList([nn.Conv1d(a,b,k,padding=k//2) for a,b,k in zip([3]+widths[:-1],widths,[5,3,3])])
            self.feature_size=widths[-1]
        self.head=nn.Linear(self.feature_size,6)
        self.projector=nn.Linear(self.feature_size,256,bias=False) if feature_kd else None

    def forward(self,ppi,return_features=False):
        mask=(ppi[:,1:2]!=0).to(ppi.dtype)
        x=torch.stack([torch.log1p(ppi[:,0])/math.log1p(65000),ppi[:,1],ppi[:,2]/1500],dim=1)
        for layer in self.blocks:x=F.relu(layer(x))*mask
        f=(x*mask).sum(-1)/mask.sum(-1).clamp_min(1)
        z=self.head(f)
        return (z,f) if return_features else z


def loss_kd(z,y,target=None,alpha=.5,tau=2.):
    if not 0<=alpha<=1 or tau<=0:raise ValueError('Invalid KD hyperparameters')
    ce=F.cross_entropy(z,y)
    if target is None:return ce
    return (1-alpha)*ce+alpha*tau*tau*F.kl_div(F.log_softmax(z/tau,dim=1),F.softmax(target.detach()/tau,dim=1),reduction='batchmean')


class EmbedderFinetuning(Enum):
    STANDARD=auto();LAYERWISE_LR=auto()


# Execute just the original optimizer function, avoiding its unrelated CLI,
# faiss, tracking and dataset dependencies. Its source hash is recorded in runs.
OFFICIAL_SOURCE=ROOT/'research/2026-09-22_plan_support/reference/tc_transfer_finetune.py'
tree=ast.parse(OFFICIAL_SOURCE.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='setup_adamw_optimizer')
namespace=dict(Config=SimpleNamespace,nn=nn,optim=torch.optim,EmbedderFinetuning=EmbedderFinetuning)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(OFFICIAL_SOURCE),'exec'),namespace)
official_optimizer=namespace['setup_adamw_optimizer']


def make_optimizer(model,lr,weight_decay,mode='standard'):
    if isinstance(model,Teacher):
        config=SimpleNamespace(lr=lr,weight_decay=weight_decay,layerwise_lr_mult=.7,
            embedder_finetuning=EmbedderFinetuning.STANDARD if mode=='standard' else EmbedderFinetuning.LAYERWISE_LR)
        optimizer=official_optimizer(config,model.embedding,model.head)
        for g in optimizer.param_groups:g['params']=[p for p in g['params'] if p.requires_grad]
        trainable={id(p) for p in model.parameters() if p.requires_grad}
        seen=[id(p) for g in optimizer.param_groups for p in g['params']]
        if set(seen)!=trainable or len(seen)!=len(set(seen)):raise ValueError('Optimizer parameter coverage mismatch')
        return optimizer
    groups=[dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim>1],weight_decay=weight_decay),
            dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim<=1],weight_decay=0.)]
    return torch.optim.AdamW(groups,lr=lr)


def make_scheduler(optimizer,epochs,steps,warmup_epochs=2):
    warmup=round(warmup_epochs*steps)
    if not 0<warmup<epochs*steps:raise ValueError('Invalid warmup length')
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs*steps-warmup)
    linear=torch.optim.lr_scheduler.LinearLR(optimizer,total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer,[linear,cosine],[warmup])
