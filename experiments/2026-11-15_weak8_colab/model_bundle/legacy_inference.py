"""Standalone inference: payload/IP/SNI-free metadata ->53 labels."""
from pathlib import Path
import hashlib,json
import numpy as np,torch
from evaluate import build_neural
from flow_core import FlowClassifier
from hybrid_core import StatsBlend

def digest(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
class Predictor:
    def __init__(self,track,device='cpu',bundle=None):
        root=Path(bundle) if bundle else Path(__file__).resolve().parent
        self.manifest=json.loads((root/'manifest.json').read_text());self.record=self.manifest['tracks'][track]
        r=self.record;self.device=device;self.classes=self.manifest['classes']
        cp=root/r['checkpoint'];bp=root/r['bias_file']
        if digest(cp)!=r['checkpoint_sha256'] or digest(bp)!=r['bias_sha256']:raise ValueError('Artifact hash mismatch')
        ck=torch.load(cp,map_location='cpu',weights_only=True);c=ck['config'];self.config=c;self.bias=json.loads(bp.read_text())
        if c.get('architecture') in ['tree_residual','stats_tree_blend']:
            from residual_tree import TreeResidual
            m=TreeResidual(ck,device)
        else:
            if c.get('architecture')=='stats_blend':m=StatsBlend(c['cnn_config'],c['stats_config'],c['stats_weight'])
            elif 'stats_mode' in c:m=FlowClassifier(c['seed'],c['arm'],'scratch',c['bn_mode'],c['stats_mode'])
            else:m=build_neural(c)
            m.load_state_dict(ck['state'],strict=True);m.to(device)
        self.model=m.eval();self.batch=8192 if c.get('architecture') in ['tree_residual','stats_tree_blend'] else 1024
    @torch.inference_mode()
    def predict(self,ppi,flowstats37=None):
        x=np.asarray(ppi,dtype='f4')
        if x.ndim!=3 or x.shape[1:]!=(3,30):raise ValueError('ppi must have shape[N,3,30], channels IPT_ms,direction,size_bytes')
        if not np.isfinite(x).all() or not np.isin(x[:,1],[-1,0,1]).all():raise ValueError('Invalid or nonfinite packet metadata')
        if (x[:,2]<0).any() or (x[:,2]>1500).any() or (x[:,2]!=np.floor(x[:,2])).any():raise ValueError('size must be canonical integer0..1500')
        if (x[:,0]<0).any() or (x[:,0]>65000).any():raise ValueError('IPT must be canonical milliseconds0..65000')
        s=flowstats37
        if self.record['scope']=='whole_flow':
            if s is None:raise ValueError('This track requires whole-flow37 metadata; first30 statistics are not equivalent')
            s=np.asarray(s,dtype='f4')
            if s.shape!=(len(x),37) or not np.isfinite(s).all() or (s<0).any():raise ValueError('flowstats37 must be finite nonnegative[N,37]')
        elif 'stats_mode' in self.config:s=np.zeros((len(x),37),dtype='f4')
        b=np.array(self.bias['bias'],dtype='f8');result=[]
        for lo in range(0,len(x),self.batch):
            xx=x[lo:lo+self.batch];xt=torch.as_tensor(xx,device=self.device)
            z=self.model(xt,torch.as_tensor(s[lo:lo+len(xx)],device=self.device)) if 'stats_mode' in self.config else self.model(xt)
            z=z.cpu().numpy();bb=b
            if b.ndim==2:bb=b[np.searchsorted(self.bias['length_boundaries'],(xx[:,1]!=0).sum(1),side='left')]
            result.append((z+bb).argmax(1).astype('i2'))
        return np.concatenate(result) if result else np.empty(0,'i2')
