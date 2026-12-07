"""Classify services using a similarity function trained on different mobile capture setups."""
from mobile_runtime import MobileClassifier
from packet_landmarks import landmarks,ascending
from pathlib import Path
import numpy as np
import torch,argparse
def unit(x):return x/np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True))
class VerifiedMobileClassifier(MobileClassifier):
    def __init__(self,teacher_root,reference,weights,parameters):
        super().__init__(teacher_root,reference,weights)
        with np.load(parameters,allow_pickle=False) as a:self.par=dict(a)
        self.temp=float(self.par['temperature']);self.mix=float(self.par['mix'])
    def cosine(self,q,st,e):
        from classifier import flow_features
        early=q.copy();early[:,:,8:]=0;late=np.zeros_like(q);late[:,:,:22]=q[:,:,8:]
        samples=[]
        for x in (q,early,late):
            t=self.transform(x.copy());samples.append(unit(self.embedding(torch.from_numpy(np.ascontiguousarray(t))).numpy()))
        for j,x in enumerate([flow_features(q,st,e,'aligned'),landmarks(ascending(q),st)[0]],3):
            samples.append(unit(((x-self.par['center'+str(j)])/self.par['spread'+str(j)]).clip(-4,4)))
        sims=np.stack([x.astype('f4')@self.par['v'+str(j)].astype('f4').T for j,x in enumerate(samples)],2)
        w=self.par['coef'];return ((sims@w)+self.par['intercept'])/max(.05,np.linalg.norm(w))
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('teacher_root',type=Path);arg.add_argument('input',type=Path);arg.add_argument('output',type=Path);a=arg.parse_args()
    root=Path(__file__).resolve().parent
    m=VerifiedMobileClassifier(a.teacher_root,root/'reference.npz',root/'domain_embedding.pth',root/'verification.npz')
    with np.load(a.input,allow_pickle=False) as v:np.save(a.output,m.predict(v['X'],v['s'],v['extra']))
