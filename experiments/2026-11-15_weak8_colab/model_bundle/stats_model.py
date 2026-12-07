from flow_core import *
class StatsMLP(nn.Module):
    def __init__(self,seed=2815,arm='no_ipt'):
        super().__init__();torch.manual_seed(seed);self.arm=arm
        self.net=nn.Sequential(nn.Linear(69,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.1),
            nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))
    def forward(self,s):return self.net(flow_features(s,self.arm,'full'))

@torch.inference_mode()
def infer_stats(m,s,ix,device='cuda'):
    m.eval();return np.concatenate([m(torch.as_tensor(np.array(s[ix[i:i+8192]],dtype='f4'),device=device)).cpu().numpy() for i in range(0,len(ix),8192)])
