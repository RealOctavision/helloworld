from pathlib import Path
import hashlib,importlib.util,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cesnet_models.models import model_30pktTCNET_256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PUBLIC=HERE/'public_checkpoint.pth'
import os
HEAD_HIDDEN=int(os.environ.get('HEAD_HIDDEN','2048'))  # widehead experiment: position-readout MLP hidden (original recipe 256)
DATA=HERE/'data';C=53
# Domain-decomposed head: when GROUPS=1 the position head predicts domain groups (groups.json, training-time
# sub-labels from SNI) and service logits are the log-sum-exp of each service's groups. The model input is unchanged.
GROUPS=os.environ.get('GROUPS','0')=='1'
OWNER=json.loads((HERE/os.environ.get('GROUPS_FILE','groups.json')).read_text())['owner'] if GROUPS else None  # GROUPS_FILE=fine/groups.json for gf815 (556 groups)

class GroupHead(nn.Module):
    """Service logit = logsumexp of that service's group logits; the last group logits stay in .groups for the auxiliary loss."""
    def __init__(self,owner):
        super().__init__();owner=np.asarray(owner);g=len(owner);width=int(np.bincount(owner,minlength=C).max())
        index=np.full((C,width),g,dtype='i8')
        for c in range(C):
            members=np.flatnonzero(owner==c);index[c,:len(members)]=members
        self.register_buffer('index',torch.as_tensor(index))
    def forward(self,z):
        self.groups=z
        pad=torch.cat([z,torch.full_like(z[:,:1],-1e4)],1)
        return torch.logsumexp(pad[:,self.index],dim=-1)

def dump(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def setup(threads=4):
    torch.set_num_threads(threads);torch.backends.nnpack.set_flags(False)

class StableGeM(nn.Module):
    def __init__(self,o):
        super().__init__();self.p=o.p;self.eps=o.eps
    def forward(self,x):
        z=x.clamp(min=self.eps).log()*self.p
        return ((torch.logsumexp(z,dim=-1,keepdim=True)-math.log(x.shape[-1]))/self.p).exp()

class Classifier(nn.Module):
    def __init__(self,seed=815,arm='with_ipt',readout='linear',initial='public',bn_mode='auto',time_mode='raw'):
        super().__init__();torch.manual_seed(seed+10000)
        w=model_30pktTCNET_256(weights=None)
        if initial=='public':
            state=torch.load(PUBLIC,map_location='cpu',weights_only=True);state.pop('arcface_module.W',None);w.load_state_dict(state,strict=True)
        self.backbone=w.backbone_model;self.backbone.save_psizes_hist=False
        self.backbone.mlp_shared=nn.Identity();self.backbone.use_mlp_shared=False
        self.backbone.cnn_ppi_global_pool[0]=StableGeM(self.backbone.cnn_ppi_global_pool[0])
        self.arm,self.readout,self.initial=arm,readout,initial
        self.bn_mode=bn_mode
        self.time_mode=time_mode
        torch.manual_seed(seed+20000)
        if readout=='linear':self.head=nn.Linear(448,C)
        elif readout=='mlp':self.head=nn.Sequential(nn.LayerNorm(448),nn.Linear(448,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
        elif readout=='wide':self.head=nn.Sequential(nn.LayerNorm(448),nn.Linear(448,1024),nn.GELU(),nn.Dropout(.1),nn.Linear(1024,C))
        elif readout=='ordered_residual':
            self.head=nn.Sequential(nn.LayerNorm(448),nn.Linear(448,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
            self.ordered=nn.Sequential(nn.Conv1d(448,64,1),nn.GELU(),nn.Flatten(),nn.LayerNorm(64*30),nn.Linear(64*30,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
            nn.init.zeros_(self.ordered[-1].weight);nn.init.zeros_(self.ordered[-1].bias)
            self.backbone.cnn_ppi.register_forward_hook(self._capture)
        elif readout=='position':
            out=len(OWNER) if GROUPS else C
            self.head=nn.Sequential(nn.LayerNorm(1792),nn.Linear(1792,HEAD_HIDDEN),nn.GELU(),nn.Dropout(.1),nn.Linear(HEAD_HIDDEN,out))
            if GROUPS:self.head.append(GroupHead(OWNER))
            self.backbone.cnn_ppi.register_forward_hook(self._capture)
        else:raise ValueError(readout)
    def _capture(self,module,inputs,out):self.sequence=out
    def train(self,mode=True):
        super().train(mode)
        if mode and (self.bn_mode=='frozen' or (self.bn_mode=='auto' and self.initial=='public')):
            for m in self.backbone.modules():
                if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
        return self
    def features(self,x):
        if self.arm=='no_ipt':x=x.clone();x[:,0]=0
        elif self.time_mode=='relative':
            x=x.clone();t=x[:,0];valid=(x[:,1]!=0)&(t>0)
            scale=((t.clamp(min=1e-12).log()*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp(min=1)).exp()
            x[:,0]=(16*t/scale).clamp(0,65000)*(x[:,1]!=0)
        z=self.backbone.forward_features(x,None)
        if self.readout=='position':
            # Preserve coarse order lost by global pooling. Same backbone, first30 only.
            z=torch.cat([z,F.adaptive_avg_pool1d(self.sequence,3).flatten(1)],dim=1)
        return z
    def forward(self,x):
        z=self.features(x);out=self.head(z)
        return out+self.ordered(self.sequence) if self.readout=='ordered_residual' else out

class PacketMLP(nn.Module):
    """Position-specific dense model with discrete size tokens, no convolution.

    Proposed local baseline, not a reproduction or claimed novel publication.
    Optional public initialization transfers only the packet-size lookup table.
    """
    def __init__(self,seed=815,arm='no_ipt',initial='scratch'):
        super().__init__();torch.manual_seed(seed+10000);self.arm=arm
        self.size_embedding=nn.Embedding(1501,20,padding_idx=0)
        nn.init.normal_(self.size_embedding.weight,0,.1)
        with torch.no_grad():self.size_embedding.weight[0].zero_()
        if initial=='public':
            w=Classifier(seed,arm)
            self.size_embedding.weight.data.copy_(w.backbone.packet_size_nn_embedding.weight.detach())
            del w
        self.time_embedding=nn.Embedding(65,10)
        width=35 if arm=='with_ipt' else 25
        torch.manual_seed(seed+20000)
        self.head=nn.Sequential(nn.Linear(30*width,512),nn.ReLU(),nn.LayerNorm(512),nn.Dropout(.1),
            nn.Linear(512,256),nn.ReLU(),nn.LayerNorm(256),nn.Dropout(.1),nn.Linear(256,C))
    def features(self,x):
        size=x[:,2];direction=x[:,1];valid=(direction!=0).float()
        f=[self.size_embedding(size.long()),(size/1500)[...,None],(torch.log1p(size)/8)[...,None],
           (direction>0).float()[...,None],(direction<0).float()[...,None],valid[...,None]]
        if self.arm=='with_ipt':
            bucket=(torch.log2(1+x[:,0])*4).long().clamp(0,64)
            f.append(self.time_embedding(bucket)*valid[...,None])
        return torch.cat(f,dim=-1).flatten(1)
    def forward(self,x):return self.head(self.features(x))

class DirectionBlock(nn.Module):
    def __init__(self,width=96):
        super().__init__();self.self_map=nn.Linear(width,width);self.chrono_map=nn.Linear(width,width,bias=False)
        self.direction_map=nn.Linear(width,width,bias=False);self.norm=nn.LayerNorm(width);self.drop=nn.Dropout(.1)
    def forward(self,h,previous,next_,mask):
        chrono=(torch.cat([h[:,:1],h[:,:-1]],1)+torch.cat([h[:,1:],h[:,-1:]],1))*.5
        gather=lambda ix:torch.gather(h,1,ix[:,:,None].expand(-1,-1,h.shape[-1]))
        directional=(gather(previous)+gather(next_))*.5
        z=self.self_map(h)+self.chrono_map(chrono)+self.direction_map(directional)
        return self.norm(h+self.drop(F.gelu(z)))*mask[:,:,None]

class PacketGraph(nn.Module):
    """Metadata-only chronological + same-direction relations, proposed baseline.

    Inspired by bidirectional traffic-graph literature, not GraphMux reproduction.
    Same parameterization for IPT arms and chronological-only relation control.
    """
    def __init__(self,seed=815,arm='no_ipt',initial='scratch',graph_mode='directional',width=192):
        super().__init__();self.arm=arm;self.graph_mode=graph_mode;torch.manual_seed(seed+10000)
        w=Classifier(seed,arm,initial=initial)
        self.size_embedding=copy_embedding(w.backbone.packet_size_nn_embedding)
        self.time_embedding=copy_embedding(w.backbone.packet_ipt_nn_embedding)
        self.register_buffer('ipt_bins',w.backbone.ipt_bins.detach().clone());del w
        torch.manual_seed(seed+20000)
        self.position=nn.Parameter(torch.randn(30,width)*.02)
        self.input_map=nn.Sequential(nn.Linear(32,width),nn.LayerNorm(width),nn.GELU())
        self.blocks=nn.ModuleList([DirectionBlock(width) for _ in range(4)])
        self.head=nn.Sequential(nn.LayerNorm(4*width),nn.Linear(4*width,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
    def neighbors(self,direction):
        b,n=direction.shape;j=torch.arange(n,device=direction.device);row=j[None,:,None];col=j[None,None,:]
        if self.graph_mode=='chronological':return (j-1).clamp(0,n-1)[None].expand(b,-1),(j+1).clamp(0,n-1)[None].expand(b,-1)
        same=(direction[:,:,None]==direction[:,None,:])&(direction[:,:,None]!=0)
        prev=torch.where(same&(col<row),col,-1).amax(-1);next_=torch.where(same&(col>row),col,n).amin(-1)
        prev=torch.where(prev<0,j[None],prev);next_=torch.where(next_==n,j[None],next_)
        return prev,next_
    def features(self,x):
        direction=x[:,1];mask=(direction!=0).float();timing=x[:,0] if self.arm=='with_ipt' else torch.zeros_like(x[:,0])
        bucket=torch.bucketize(timing.contiguous(),self.ipt_bins)
        z=torch.cat([self.size_embedding(x[:,2].long()),self.time_embedding(bucket),
                     (direction>0).float()[...,None],(direction<0).float()[...,None]],dim=-1)
        h=(self.input_map(z)+self.position)*mask[:,:,None];prev,next_=self.neighbors(direction)
        for block in self.blocks:h=block(h,prev,next_,mask)
        mean=h.sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        coarse=F.adaptive_avg_pool1d(h.transpose(1,2),3).flatten(1)
        return torch.cat([mean,coarse],dim=1)
    def forward(self,x):return self.head(self.features(x))

def copy_embedding(original):
    import copy
    return copy.deepcopy(original)

class LogitEnsemble(nn.Module):
    def __init__(self,models,weights):
        super().__init__();self.models=nn.ModuleList(models)
        self.register_buffer('weights',torch.tensor(weights,dtype=torch.float32))
    def forward(self,x):
        return sum(weight*model(x) for weight,model in zip(self.weights,self.models))

class PacketTransformer(nn.Module):
    """Small first30 metadata Transformer; no payload or pretrained LM.

    Shares the graph model's token embeddings and pooled/position readout idea,
    while replacing its fixed local relations with learned global attention.
    """
    def __init__(self,seed=815,arm='no_ipt',initial='public',width=192):
        super().__init__();self.arm=arm;torch.manual_seed(seed+10000)
        w=Classifier(seed,arm,initial=initial)
        self.size_embedding=copy_embedding(w.backbone.packet_size_nn_embedding)
        self.time_embedding=copy_embedding(w.backbone.packet_ipt_nn_embedding)
        self.register_buffer('ipt_bins',w.backbone.ipt_bins.detach().clone());del w
        torch.manual_seed(seed+20000)
        self.position=nn.Parameter(torch.randn(30,width)*.02)
        self.input_map=nn.Sequential(nn.Linear(32,width),nn.LayerNorm(width),nn.GELU())
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,6,width*2,.1,
            activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.final_norm=nn.LayerNorm(width)
        self.head=nn.Sequential(nn.LayerNorm(4*width),nn.Linear(4*width,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
    def features(self,x):
        direction=x[:,1];mask=direction!=0
        timing=x[:,0] if self.arm=='with_ipt' else torch.zeros_like(x[:,0])
        bucket=torch.bucketize(timing.contiguous(),self.ipt_bins)
        z=torch.cat([self.size_embedding(x[:,2].long()),self.time_embedding(bucket),
            (direction>0).float()[...,None],(direction<0).float()[...,None]],dim=-1)
        h=self.input_map(z)+self.position
        padding=~mask;safe_padding=padding.clone();safe_padding[:,0]&=mask.any(1)
        for block in self.blocks:h=block(h,src_key_padding_mask=safe_padding)
        h=self.final_norm(h)*mask[:,:,None]
        mean=h.sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        coarse=F.adaptive_avg_pool1d(h.transpose(1,2),3).flatten(1)
        return torch.cat([mean,coarse],dim=1)
    def forward(self,x):return self.head(self.features(x))

def metric(y,p):
    cm=np.bincount(np.asarray(y,dtype='i8')*C+np.asarray(p,dtype='i8'),minlength=C*C).reshape(C,C)
    support,pred=cm.sum(1),cm.sum(0);tp=cm.diagonal().astype('f8')
    div=lambda x,y:np.divide(x,y,out=np.zeros(C),where=y>0)
    pr,re,f=div(tp,pred),div(tp,support),div(2*tp,support+pred)
    return dict(macro_f1=float(f.mean()),accuracy=float(tp.sum()/max(1,cm.sum())),macro_recall=float(re.mean()),
        supported_macro_f1=float(f[support>0].mean()) if (support>0).any() else 0.,
        precision=pr.tolist(),recall=re.tolist(),f1=f.tolist(),support=support.tolist(),confusion=cm.tolist(),rows=int(cm.sum()))

@torch.inference_mode()
def infer(model,x,indices,device,batch=1024,feature=False):
    model.eval();out=[]
    for i in range(0,len(indices),batch):
        a=torch.as_tensor(np.array(x[indices[i:i+batch]],dtype='f4'),device=device)
        z=model.features(a) if feature else model(a)
        out.append(z.cpu().numpy())
    r=np.concatenate(out);assert np.isfinite(r).all();return r

def load_arrays():return {k:np.load(DATA/f'{k}.npy',mmap_mode='r') for k in ['X','y','id','month','split']}

def calibration(logits,y,train_prior,sample_prior):
    direction=np.log(np.maximum(train_prior,1e-9))-np.log(np.maximum(sample_prior,1e-9))
    scores=[]
    for alpha in [0.,.25,.5,.75,1.,1.5,2.]:
        bias=alpha*direction;score=metric(y,(logits+bias).argmax(1))['macro_f1'];scores.append((score,alpha))
    score,alpha=max(scores,key=lambda z:(z[0],-z[1]))
    return dict(alpha=alpha,bias=(alpha*direction).tolist(),calibration_macro_f1=score,grid=[dict(alpha=a,macro_f1=s) for s,a in scores])
