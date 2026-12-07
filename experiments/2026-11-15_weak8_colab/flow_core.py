"""Full-flow metadata is a distinct observation-budget track."""
from core import *

def flow_features(s,arm,mode):
    assert s.shape[1]==37
    s=s.float().clamp(min=0)
    if mode=='zero':s=torch.zeros_like(s)
    elif arm=='no_ipt':
        s=s.clone();s[:,20:]=0
    out=[torch.log1p(s[:,:4])/10]
    for lo in [4,12]:
        h=s[:,lo:lo+8];out += [h/h.sum(1,keepdim=True).clamp(min=1),torch.log1p(h)/10]
    out.append(torch.log1p(s[:,20:21])/10)
    for lo in [21,29]:
        h=s[:,lo:lo+8];out += [h/h.sum(1,keepdim=True).clamp(min=1),torch.log1p(h)/10]
    return torch.cat(out,1)

class FlowClassifier(Classifier):
    def __init__(self,seed=1815,arm='with_ipt',initial='scratch',bn_mode='train',stats_mode='full'):
        super().__init__(seed,arm,'mlp',initial,bn_mode)
        self.stats_mode=stats_mode
        torch.manual_seed(seed+40000)
        self.flow_norm=nn.LayerNorm(448)
        self.flow=nn.Sequential(nn.Linear(448+69,256),nn.GELU(),nn.LayerNorm(256),nn.Dropout(.1),
            nn.Linear(256,128),nn.GELU(),nn.Linear(128,C))
        nn.init.zeros_(self.flow[-1].weight);nn.init.zeros_(self.flow[-1].bias)
    def forward(self,x,stats):
        z=self.features(x)
        return self.head(z)+self.flow(torch.cat([self.flow_norm(z),flow_features(stats,self.arm,self.stats_mode)],1))

@torch.inference_mode()
def infer_flow(model,x,stats,indices,device,batch=1024):
    model.eval();out=[]
    for i in range(0,len(indices),batch):
        ix=indices[i:i+batch]
        xx=torch.as_tensor(np.array(x[ix],dtype='f4'),device=device)
        ss=torch.as_tensor(np.array(stats[ix],dtype='f4'),device=device)
        out.append(model(xx,ss).cpu().numpy())
    r=np.concatenate(out);assert np.isfinite(r).all();return r
