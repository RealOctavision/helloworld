from core import *
from stats_model import StatsMLP
from evaluate import build_neural as build_cnn

class StatsBlend(nn.Module):
    def __init__(self,cnn_config,stats_config,weight):
        super().__init__();self.cnn=build_cnn(cnn_config);self.stats=StatsMLP(stats_config['seed'],stats_config['arm'])
        self.register_buffer('stats_weight',torch.tensor(weight,dtype=torch.float32))
    def forward(self,x,s):
        cnn=self.cnn(x);stats=self.stats(s)
        if self.stats_weight.ndim:
            # Class-specific weights must be invariant to each expert's
            # arbitrary per-row additive logit offset.
            cnn=cnn-cnn.mean(1,keepdim=True);stats=stats-stats.mean(1,keepdim=True)
        return (1-self.stats_weight)*cnn+self.stats_weight*stats
