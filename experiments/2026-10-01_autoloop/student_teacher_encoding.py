"""Frozen teacher packet embeddings added through a zero-initialized student branch."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import student_lab as s
import student_width4


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class EncodedStudent(nn.Module):
    def __init__(self, base, options):
        super().__init__(); self.options=options; self.drop=base.drop
        self.blocks=base.blocks; self.head=base.head; self.adapter=base.adapter
        self.size_embedding=nn.Embedding(1501,20,padding_idx=0).requires_grad_(False)
        self.ipt_embedding=nn.Embedding(200,10,padding_idx=0).requires_grad_(False)
        self.register_buffer('ipt_bins',torch.arange(200,dtype=torch.int64))
        self.encoding_conv=nn.Conv1d(32,128,5,padding=2,bias=False)
        nn.init.zeros_(self.encoding_conv.weight)

    def encode(self,clean):
        ipt=self.ipt_embedding(torch.bucketize(clean[:,0].contiguous(),self.ipt_bins))
        size=self.size_embedding(clean[:,2].long())
        direction=clean[:,1]
        return torch.cat([ipt,(direction>0).int().unsqueeze(-1),(direction<0).int().unsqueeze(-1),size],dim=2).transpose(1,2)

    def forward_features(self,ppi):
        if ppi.ndim!=3 or ppi.shape[1:]!=(3,30):raise ValueError('Expected clipped PPI shape (N,3,30)')
        mask=(ppi[:,1:2]!=0).clone();mask[:,:,self.options['packets']:]=False
        clean=torch.where(mask,ppi,0.)
        x=torch.stack([torch.log1p(clean[:,0])/np.log1p(65000),clean[:,1],clean[:,2]/1500],dim=1)
        x=F.relu(self.blocks[0](x)+self.encoding_conv(self.encode(clean)*mask))*mask
        for layer in self.blocks[1:]:x=F.relu(layer(x))*mask
        return s.legacy.masked_mean(x,mask)

    def forward(self,ppi):
        return self.head(self.forward_features(ppi))


def teacher_state(teacher):
    b=teacher.backbone
    assert not b.pe_size_include_dir and b.pe_onehot_dirs and b.pe_ipt_processing.name=='EMBED'
    result={'size_embedding.weight':b.packet_size_nn_embedding.weight.detach().cpu().clone(),
            'ipt_embedding.weight':b.packet_ipt_nn_embedding.weight.detach().cpu().clone(),
            'ipt_bins':b.ipt_bins.detach().cpu().clone()}
    assert [tuple(x.shape) for x in result.values()]==[(1501,20),(200,10),(200,)]
    assert (result['ipt_bins'][1:]>result['ipt_bins'][:-1]).all()
    return result


def extend_state(original,encoding):
    return dict(original,**encoding,**{'encoding_conv.weight':torch.zeros(128,32,5)})


def verify_encoding(model,teacher,ppi):
    captured=[]
    handle=teacher.backbone.cnn_ppi_stem.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    try:
        with torch.no_grad():teacher(ppi)
    finally:handle.remove()
    mask=ppi[:,1:2]!=0
    assert len(captured)==1 and torch.equal(model.encode(ppi)*mask,captured[0]*mask)


@contextmanager
def enabled():
    with student_width4.enabled():
        original_settings,original_factory=s.settings,s.make_model
        def settings(config):
            result=original_settings(config)
            if result.get('input_encoding') is not None:
                if (result['input_encoding']!='frozen_teacher' or result['architecture']!='width4' or result['drop'] is not None
                        or result['feature_weight']!=0 or result.get('encoding_variant_sha256')!=source_sha256()):
                    raise ValueError('Unsupported or unbound input encoding variant')
            return result
        def make_model(config,pretrained=False):
            options=settings(config)
            base=original_factory({k:v for k,v in options.items() if k not in ['input_encoding','encoding_variant_sha256']},pretrained)
            if options.get('input_encoding') is None:return base
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(options['seed']);return EncodedStudent(base,options)
        s.settings,s.make_model=settings,make_model
        try:yield
        finally:s.settings,s.make_model=original_settings,original_factory


def self_check():
    torch.set_num_threads(1)
    config=dict(model='M5',architecture='width4',capacity_variant_sha256=student_width4.source_sha256(),seed=42,feature_weight=0.)
    extended=dict(config,input_encoding='frozen_teacher',encoding_variant_sha256=source_sha256())
    teacher=s.teacher_lab.make_model(dict(model='M2',tap='pooled')).eval()
    encoding=teacher_state(teacher)
    with enabled():
        old=s.make_model(config);model=s.make_model(extended);model.load_state_dict(extend_state(old.state_dict(),encoding),strict=True)
        x=torch.zeros(4,3,30);x[:3,1,:12]=1;x[1,1,:6]=-1;x[:3,2,:12]=500;x[0,2,0]=1200;x[:3,0,1:12]=25;x[2,0,0]=65000
        verify_encoding(model,teacher,x)
        assert torch.equal(old(x),model(x)) and model.forward_features(x).shape==(4,256)
        dirty=x.clone();mask=dirty[:,1]==0;dirty[:,0][mask]=123;dirty[:,2][mask]=999
        assert torch.equal(model(x),model(dirty))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        F.cross_entropy(model(x),torch.arange(4)).backward()
        assert model.encoding_conv.weight.grad.abs().sum()>0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(torch.equal(model.state_dict()[k],v) for k,v in encoding.items())
        assert not torch.equal(old(x),model(x))
        copy=s.make_model(extended);copy.load_state_dict(model.state_dict(),strict=True);assert torch.equal(copy(x),model(x))
        assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in old.parameters())==52500
        try:s.make_model(dict(extended,encoding_variant_sha256='changed'))
        except ValueError:pass
        else:raise AssertionError('Unbound encoding accepted')
    print('PASS: teacher encoding parity, exact initial logits, padding/empty rows, branch gradients, frozen tables, strict reload, source binding')


if __name__=='__main__':self_check()
