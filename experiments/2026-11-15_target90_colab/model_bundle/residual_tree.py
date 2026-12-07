"""Frozen CNN plus boosted metadata residual; all model fitting is on train0."""
from core import *
from evaluate import build_neural
from flow_core import flow_features
import xgboost as xgb

def tree_features(x,s,z,arm,scope):
    x=np.asarray(x,dtype='f4');size=x[:,2];direction=x[:,1]
    timing=np.log1p(x[:,0]) if arm=='with_ipt' else np.zeros_like(size)
    counts=np.stack([(direction!=0).sum(1),(direction>0).sum(1),(direction<0).sum(1),
        ((direction[:,1:]!=direction[:,:-1])&(direction[:,1:]!=0)&(direction[:,:-1]!=0)).sum(1)],1)
    stats=flow_features(torch.as_tensor(np.array(s,dtype='f4')),arm,'full' if scope=='whole_flow' else 'zero').numpy()
    return np.ascontiguousarray(np.concatenate([size*direction,size,timing,counts,z,stats],1),dtype='f4')

class TreeResidual(nn.Module):
    def __init__(self,checkpoint,device='cpu'):
        super().__init__();c=checkpoint['config'];self.config=c
        self.cnn=build_neural(c['cnn_config']);self.cnn.load_state_dict(checkpoint['state']);self.cnn.to(device).eval()
        self.booster=xgb.Booster();self.booster.load_model(bytearray(checkpoint['tree_bytes'].numpy().tobytes()))
        self.booster.set_param({'device':'cuda' if str(device).startswith('cuda') else 'cpu','nthread':2})
    @torch.inference_mode()
    def forward(self,x,s):
        if self.config.get('architecture')=='stats_tree_blend':
            # Algebraic validation cache used CNN batch1024. Preserve that
            # kernel shape while batching tree prediction more efficiently.
            z=np.concatenate([self.cnn(x[i:i+1024]).cpu().numpy() for i in range(0,len(x),1024)])
            f=np.ascontiguousarray(flow_features(s.cpu(),self.config['arm'],'full').numpy())
            tree=self.booster.predict(xgb.DMatrix(f,nthread=2),output_margin=True)
            weight=self.config['stats_weight'];return torch.from_numpy((1-weight)*z+weight*tree)
        z=self.cnn(x).cpu().numpy()
        f=tree_features(x.cpu().numpy(),s.cpu().numpy(),z,self.config['arm'],self.config['scope'])
        out=self.booster.predict(xgb.DMatrix(f,base_margin=z,nthread=2),output_margin=True)
        return torch.from_numpy(out)
