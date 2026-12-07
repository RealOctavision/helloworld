"""Opt-in mean/max pooling; unchanged convolutional weights and zero initial max branch."""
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


class MeanMaxHead(nn.Module):
    def __init__(self, mean_head):
        super().__init__(); self.mean=mean_head
        self.maximum=nn.Linear(mean_head.in_features,mean_head.out_features,bias=False)
        nn.init.zeros_(self.maximum.weight)

    def forward(self,x):
        mean,maximum=x.split(self.mean.in_features,dim=1)
        return self.mean(mean)+self.maximum(maximum)


class MeanMaxStudent(nn.Module):
    def __init__(self, base, options):
        super().__init__(); self.options=options; self.drop=base.drop
        self.blocks=base.blocks; self.adapter=base.adapter; self.head=MeanMaxHead(base.head)

    def forward_features(self,ppi):
        if ppi.ndim!=3 or ppi.shape[1:]!=(3,30):raise ValueError('Expected clipped PPI shape (N,3,30)')
        mask=(ppi[:,1:2]!=0).clone();mask[:,:,self.options['packets']:]=False
        clean=torch.where(mask,ppi,0.)
        x=torch.stack([torch.log1p(clean[:,0])/np.log1p(65000),clean[:,1],clean[:,2]/1500],dim=1)
        for layer in self.blocks:x=F.relu(layer(x))*mask
        # Padding is zero and activations are nonnegative, including an entirely empty row.
        return torch.cat([s.legacy.masked_mean(x,mask),x.amax(dim=2)],dim=1)

    def forward(self,ppi):
        return self.head(self.forward_features(ppi))


def extend_state(original):
    result={('head.mean.'+k.removeprefix('head.') if k.startswith('head.') else k):v for k,v in original.items()}
    result['head.maximum.weight']=torch.zeros_like(original['head.weight'])
    return result


@contextmanager
def enabled():
    with student_width4.enabled():
        original_settings,original_factory=s.settings,s.make_model
        def settings(config):
            result=original_settings(config)
            if result.get('pooling') is not None:
                if (result['pooling']!='mean_max' or result['architecture']!='width4' or result['drop'] is not None
                        or result['feature_weight']!=0 or result.get('pooling_variant_sha256')!=source_sha256()):
                    raise ValueError('Unsupported or unbound mean/max variant')
            return result
        def make_model(config,pretrained=False):
            options=settings(config)
            base=original_factory({k:v for k,v in options.items() if k not in ['pooling','pooling_variant_sha256']},pretrained)
            if options.get('pooling') is None:return base
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(options['seed']);return MeanMaxStudent(base,options)
        s.settings,s.make_model=settings,make_model
        try:yield
        finally:s.settings,s.make_model=original_settings,original_factory


def self_check():
    torch.set_num_threads(1)
    config=dict(model='M5',architecture='width4',capacity_variant_sha256=student_width4.source_sha256(),seed=42,feature_weight=0.)
    extended=dict(config,pooling='mean_max',pooling_variant_sha256=source_sha256())
    with enabled():
        original=s.make_model(config);model=s.make_model(extended);model.load_state_dict(extend_state(original.state_dict()),strict=True)
        x=torch.zeros(4,3,30);x[0,1,0]=1;x[0,2,0]=1200;x[1:,1,:12]=1;x[1:,2,:12]=500;x[1:,0,1:12]=25;x[3]=0
        assert torch.equal(original(x),model(x))
        assert model.forward_features(x).shape==(4,512)
        dirty=x.clone();invalid=dirty[:,1]==0;dirty[:,0][invalid]=123;dirty[:,2][invalid]=999
        assert torch.equal(model(x),model(dirty))
        loss=F.cross_entropy(model(x),torch.arange(4));loss.backward()
        assert model.head.maximum.weight.grad.abs().sum()>0 and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        with torch.no_grad():model.head.maximum.weight.add_(.01)
        assert not torch.equal(original(x),model(x))
        copy=s.make_model(extended);copy.load_state_dict(model.state_dict(),strict=True);assert torch.equal(copy(x),model(x))
        assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in original.parameters())==256*len(s.legacy.CLASSES)
        try:s.make_model(dict(extended,pooling_variant_sha256='changed'))
        except ValueError:pass
        else:raise AssertionError('Unbound variant accepted')
    print('PASS: exact initial logits, padded/empty rows, max-branch gradients, head-feature compatibility, reload and source binding')


if __name__=='__main__':self_check()
