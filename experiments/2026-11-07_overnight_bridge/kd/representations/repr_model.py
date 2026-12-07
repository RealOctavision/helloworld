"""Single-pass frozen Prefix3 plus an optional direct readout of its own input/taps."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from setup_kd import OUT, SEEDS, np, rc, torch
from lock_dev import load_model
from frozen_kd import empty_prefix
from torch import nn
from torch.nn import functional as F

AREA=OUT/"representations"
VIEWS=("L","R","M","RM")
LOSSES=("CE","KD")
STEPS=(600,1500,3000)
ALPHAS=(.25,.5,1.)
WIDTH=24
DIM=714


def projector(dim,width):
    g=torch.Generator().manual_seed(15981+dim)
    return torch.linalg.qr(torch.randn(dim,width,generator=g),mode="reduced")[0].T.contiguous()


class FeatureBlocks(nn.Module):
    def __init__(self,blocks,view):
        super().__init__()
        assert len(blocks)==3
        self.blocks=blocks
        self.use_middle="M" in view
        self.register_buffer("u",projector(256,48))
        self.register_buffer("v",projector(384,64))

    def forward(self,x):
        second=self.blocks[1](self.blocks[0](x))
        third=self.blocks[2](second)
        if not self.use_middle:
            return third,None
        pos2=(self.u@F.adaptive_avg_pool1d(second,6)).flatten(1)
        pos3=(self.v@F.adaptive_avg_pool1d(third,4)).flatten(1)
        return third,torch.cat((pos2,pos3),1)


class Extractor(nn.Module):
    def __init__(self,source,view,student=None):
        super().__init__()
        self.student=(load_model("KD",source) if student is None else student).eval().requires_grad_(False)
        enc=self.student.encoder
        assert not enc.use_mlp_flowstats and not enc.use_mlp_shared
        assert isinstance(enc.cnn_ppi_global_pool,nn.Identity)
        enc.cnn_ppi=FeatureBlocks(enc.cnn_ppi,view)
        self.raw="R" in view

    def forward(self,x):
        # The unmodified CESNET embedding/stem calls our three original convolution blocks.
        final,middle=self.student.encoder.forward_features(x,None)
        logits=self.student.readout(final)
        if self.raw:
            dr=x[:,1];size=x[:,2]/1500
            raw=torch.cat((dr,size,dr*size,torch.log1p(x[:,0])/12,(dr!=0).float()),1)
        else:
            raw=x.new_zeros((len(x),150))
        if middle is None:
            middle=x.new_zeros((len(x),544))
        return torch.cat((logits,raw,middle),1)


class ResidualHead(nn.Module):
    def __init__(self,view):
        super().__init__()
        if view not in VIEWS:
            raise ValueError(view)
        self.view=view
        self.net=nn.Sequential(nn.Linear(DIM,WIDTH),nn.LayerNorm(WIDTH),nn.GELU(),nn.Linear(WIDTH,20))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,standard):
        # Mask AFTER centering so a disabled input has zero gradient into the first layer.
        z=standard.clone()
        if "R" not in self.view:
            z[:,20:170]=0
        if "M" not in self.view:
            z[:,170:]=0
        return self.net(z)


def checkpoint(source,view,loss,step):
    return AREA/f"checkpoints/{view}_{loss}_s{source}_{step}.pt"


class Deployment(nn.Module):
    def __init__(self,source,view,loss,step,alpha,*,deployed=None):
        super().__init__()
        self.extractor=Extractor(source,view,student=empty_prefix() if deployed else None)
        self.head=ResidualHead(view)
        self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM))
        if deployed:
            self.load_state_dict(torch.load(deployed,map_location="cpu",weights_only=True))
        else:
            self.head.load_state_dict(torch.load(checkpoint(source,view,loss,step),map_location="cpu",weights_only=True))
            stats=torch.load(AREA/f"checkpoints/norm_s{source}.pt",map_location="cpu",weights_only=True)
            self.mean.copy_(stats["mean"]);self.std.copy_(stats["std"])
        self.alpha=alpha
        self.eval()

    def forward(self,x):
        f=self.extractor(x)
        return f[:,:20]+self.alpha*self.head((f-self.mean)/self.std)


def load_representation(source=301,method="selected"):
    if source not in SEEDS:
        raise ValueError(source)
    study=rc.read(AREA/"lock.json")
    if method=="selected":
        method=study["selected"]
    if method==study["selected"]:
        asset=study["deployed"][str(source)]
        path=OUT/asset["path"]
        assert rc.sha(path)==asset["file_sha256"]
        if method=="B":
            model=empty_prefix()
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            return model.eval()
        return Deployment(source,**study["methods"][method],deployed=path)
    if method=="B":
        return load_model("KD",source)
    spec=study["methods"][method]
    view,loss,step,alpha=spec["view"],spec["loss"],spec["step"],spec["alpha"]
    rec=study["sources"][str(source)]
    assert rec["parent_checkpoint_sha256"]==rc.sha(OUT/f"ckpt/KD_s{source}.pt")
    assert rec["normalizer_sha256"]==rc.sha(AREA/f"checkpoints/norm_s{source}.pt")
    assert rec["checkpoints"][f"{view}_{loss}_{step}"]==rc.sha(checkpoint(source,view,loss,step))
    return Deployment(source,view,loss,step,alpha)


@torch.inference_mode()
def features(extractor,x,batch=256):
    result=torch.empty((len(x),DIM),dtype=torch.float32)
    for i in range(0,len(x),batch):
        result[i:i+batch]=extractor(torch.as_tensor(x[i:i+batch],dtype=torch.float32))
    return result


def predict(model,x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(3,30):
        raise ValueError("Expected canonical float32 [N,3,30] PPI")
    return rc.infer(model,x).argmax(1) if len(x) else np.empty(0,dtype=np.int64)
