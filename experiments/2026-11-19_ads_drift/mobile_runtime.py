"""Predict 53 services using the saved public mobile reference bank and a research classifier folder."""
from pathlib import Path
import argparse,sys
import numpy as np
import torch
from scipy.special import logsumexp,softmax
from cesnet_models.models import model_30pktTCNET_256,Model_30pktTCNET_256_Weights

class MobileClassifier:
    def __init__(self,teacher_root,reference,weights):
        directory=Path(teacher_root)/'experiments'/'2026-11-19_ads_drift'
        if not (directory/'shared.py').is_file():raise ValueError('The research classifier must be extracted before loading this extension')
        sys.path.insert(0,str(directory))
        from shared import ApplicationClassifier,setup,shape_features,target_scores,LABELS
        self.shape=shape_features;self.rank=target_scores;self.classes=LABELS;setup(2);self.base=ApplicationClassifier()
        self.embedding=model_30pktTCNET_256(weights=None)
        w=torch.load(weights,map_location='cpu',weights_only=True);w.pop('arcface_module.W',None);self.embedding.load_state_dict(w);self.embedding.eval()
        self.transform=Model_30pktTCNET_256_Weights.DEFAULT.value.transforms['ppi_transform']
        with np.load(reference,allow_pickle=False) as a:
            self.h=a['embedding'];self.y=a['label'];self.cap=a['capture'];self.temp=float(a['temperature']);self.mix=float(a['mix'])
        self.groups=[(c,[np.flatnonzero((self.y==c)&(self.cap==k)) for k in np.unique(self.cap[self.y==c])]) for c in np.unique(self.y)]

    def cosine(self,q,st,e):
        t=self.transform(q.copy());h=self.embedding(torch.from_numpy(np.ascontiguousarray(t))).numpy()
        return h@self.h.T
    @torch.inference_mode()
    def predict(self,x,s,extra):
        x,s,extra=[np.asarray(a,'f4') for a in (x,s,extra)]
        if x.shape!=(len(x),3,30) or s.shape!=(len(x),37) or extra.shape!=(len(x),6):raise ValueError('Expected X [N,3,30], s [N,37], extra [N,6]')
        if any(not np.isfinite(v).all() for v in (x,s,extra)) or not np.isin(x[:,1],[-1,0,1]).all():raise ValueError('Invalid raw flow')
        out=np.empty(len(x),'u1')
        for lo in range(0,len(x),128):
            sl=slice(lo,lo+128);q,st,e=x[sl],s[sl],extra[sl]
            z,v,n=self.base.components(q,st,e);base=self.rank(z,v,n,self.shape(q,st,e),self.base)[1]
            sim=self.cosine(q,st,e);score=np.full((len(q),53),-np.inf)
            for c,captures in self.groups:
                strongest=np.column_stack([sim[:,idx].max(1) for idx in captures])
                top=np.sort(strongest,axis=1)[:,-5:]
                score[:,c]=logsumexp(top/self.temp,axis=1)-np.log(top.shape[1])
            out[sl]=(self.mix*softmax(score,axis=1)+(1-self.mix)*softmax(base,axis=1)).argmax(1)
        return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('teacher_root',type=Path)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args()
    folder=Path(__file__).resolve().parent;net=MobileClassifier(a.teacher_root,folder/'reference.npz',folder/'domain_embedding.pth')
    with np.load(a.input,allow_pickle=False) as v:np.save(a.output,net.predict(v['X'],v['s'],v['extra']))
