"""Single-factor student interventions. No service-specific constants/rules."""
import math
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ['baseline', 'long150', 'size_embedding', 'rf19', 'position_pool', 'ppi_stats', 'full_stats', 'pair_relations', 'phase_direction', 'long_gap']

class Student(nn.Module):
    def __init__(self, classes, variant='baseline'):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        # Construct the baseline first so unchanged blocks receive identical initial values.
        self.blocks = nn.ModuleList([nn.Conv1d(3,32,3,padding=1),
                                     nn.Conv1d(32,64,3,padding=1),
                                     nn.Conv1d(64,64,3,padding=1)])
        self.head = nn.Linear(64,classes)
        if variant == 'rf19':
            for block, dilation in zip(self.blocks, [1,3,5]):
                block.dilation = (dilation,)
                block.padding = (dilation,)
        if variant == 'size_embedding':
            self.size_embedding = nn.Embedding(1501,8,padding_idx=0)
            self.blocks[0] = nn.Conv1d(10,32,3,padding=1)
        if variant == 'position_pool':
            self.head = nn.Linear(64*3,classes)
        if variant == 'pair_relations':
            self.blocks[0] = nn.Conv1d(7,32,3,padding=1)
        if variant in ['ppi_stats','full_stats']:
            self.summary = nn.Sequential(nn.Linear(16 if variant=='ppi_stats' else 37,16),nn.ReLU())
            self.head = nn.Linear(80,classes)
        if variant in ['phase_direction','long_gap']:
            self.summary = nn.Sequential(nn.Linear(20 if variant=='phase_direction' else 15,16),nn.ReLU())
            self.head = nn.Linear(80,classes)

    def forward(self, ppi, stats=None):
        mask = ppi[:,1:2]!=0
        x = torch.stack([torch.log1p(ppi[:,0])/math.log1p(65000),ppi[:,1],ppi[:,2]/1500],dim=1)
        if self.variant=='size_embedding':
            size = torch.where(mask[:,0],ppi[:,2],0).long()
            x = torch.cat([x[:,:2],self.size_embedding(size).transpose(1,2)],dim=1)
        if self.variant=='pair_relations':
            prev=F.pad(ppi[:,:,:-1],(1,0));same=(ppi[:,1]==prev[:,1])&(ppi[:,1]!=0)
            a,b=ppi[:,2],prev[:,2]
            rel=torch.stack([(a+b)/3000,(a-b)/1500,torch.minimum(a,b)/torch.maximum(a,b).clamp_min(1),same.float()],1)*same[:,None]
            x=torch.cat([x,rel],1)
        for block in self.blocks:
            x = F.relu(block(x))*mask
        def pool(a,m):return (a*m).sum(-1)/m.sum(-1).clamp_min(1)
        if self.variant=='position_pool':
            pooled = torch.cat([pool(x[:,:,i:i+10],mask[:,:,i:i+10])for i in [0,10,20]],1)
        else:
            pooled = pool(x,mask)
        if self.variant=='phase_direction':
            pos=torch.arange(30,device=ppi.device);early=pos<10;late=~early;fw=ppi[:,1]==1;rv=ppi[:,1]==-1
            groups=torch.stack([fw&early,rv&early,fw&late,rv&late],1);n=groups.sum(-1).clamp_min(1);sz=ppi[:,2,None,:]/1500
            mean=(groups*sz).sum(-1)/n
            std=((groups*(sz-mean[:,:,None])**2).sum(-1)/n).sqrt()
            stats=torch.cat([groups.sum(-1)/30,mean,std,(groups*sz).sum(-1)/30,(groups*(sz>=1024/1500)).sum(-1)/n],1)
        if self.variant=='long_gap':
            pos=torch.arange(30,device=ppi.device);valid=mask[:,0];parts=[]
            for region in [pos<10,pos>=10]:
                r=valid&region;den=r.sum(-1).clamp_min(1);gap=(ppi[:,0,None,:]>=torch.tensor([100,1000,10000],device=ppi.device)[None,:,None])&r[:,None,:]
                parts.extend([gap.sum(-1)/den[:,None],(gap*(pos/29)).sum(-1)/gap.sum(-1).clamp_min(1),((torch.log1p(ppi[:,0])/math.log1p(65000))*r).amax(-1)[:,None]])
            stats=torch.cat([valid.sum(-1)[:,None]/30]+parts,1)
        if self.variant in ['ppi_stats','full_stats','phase_direction','long_gap']:
            pooled = torch.cat([pooled,self.summary(stats)],1)
        return self.head(pooled)

def make_model(classes,variant,seed):
    torch.manual_seed(seed+10000)
    return Student(classes,variant)
