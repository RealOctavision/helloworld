"""Residual joint packet/flow classifier; no identifiers or decrypted inputs."""
import torch
from torch import nn
from core import Classifier
from features import features

class ContextClassifier(nn.Module):
    def __init__(self,config,arm):
        super().__init__();self.arm=arm;self.scope=config['context_scope']
        self.base=Classifier(config['seed'],arm,config['readout'],'scratch',config['bn_mode'])
        assert config['readout']=='position'
        torch.manual_seed(config['context_seed'])
        width={'stats':69,'stats_burst':94,'visible':81,'events_first30':192,'events_full':273}[self.scope]
        self.packet=nn.Sequential(nn.LayerNorm(1792),nn.Linear(1792,128),nn.GELU())
        self.metadata=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.GELU())
        self.residual=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,config['num_class']))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def forward(self,x,f):
        h=self.base.features(x)
        return self.base.head(h)+self.residual(torch.cat([self.packet(h),self.metadata(f)],1))

def forward_neural(model,x,s=None,q=None,e=None):
    """Input adapter shared by full evaluation and deployable inference."""
    if not isinstance(model,ContextClassifier):return model(x)
    if s is None and model.scope!='events_first30':raise ValueError('Context model requires whole-flow metadata')
    f=features(None,s,model.arm,model.scope,q,e)
    return model(x,torch.as_tensor(f,device=x.device))
