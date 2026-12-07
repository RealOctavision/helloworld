"""Load the optimized teacher or high-accuracy student from the extracted package."""
import os
from pathlib import Path
import sys
import importlib.util

# PyTorch, XGBoost and LightGBM must share the OpenMP runtime on this macOS build.
if __name__=='__main__' and sys.platform=='darwin':
    spec=importlib.util.find_spec('torch')
    lib=str(Path(spec.origin).parent/'lib')
    if os.environ.get('DYLD_LIBRARY_PATH')!=lib:
        os.execve(sys.executable,[sys.executable,*sys.argv],dict(os.environ,DYLD_LIBRARY_PATH=lib))

import argparse
import json
import numpy as np
import torch
from serve import Classifier,configure
from runtime_rerank import Reranker

ROOT=Path(__file__).resolve().parent
class RankedClassifier:
    def __init__(self,threads=2):
        self.reranker=Reranker()
        self.classes=self.reranker.classes
        if (ROOT/'teacher.pt').exists():
            import xgboost as xgb
            self.cnn=torch.jit.freeze(torch.jit.load(str(ROOT/'teacher.pt'),map_location='cpu').eval())
            self.tree=xgb.Booster()
            self.tree.load_model(ROOT/'tree.ubj')
            self.tree.set_param({'nthread':threads})
            self.student=None
        else:self.student=Classifier(ROOT/'g3.quicmodel')

    @torch.inference_mode()
    def predict(self,x,s,h,e,t,batch_size=512):
        if batch_size<1: raise ValueError('batch_size must be positive')
        vals=tuple(map(np.asarray,(x,s,h,e,t)))
        n=len(x)
        if [v.shape for v in vals]!=[(n,3,30),(n,37),(n,9),(n,30),(n,42)]:
            raise ValueError('Invalid flow tensor shapes')
        out=[]
        for lo in range(0,n,batch_size):
            xx,ss,hh,ee,tt=(v[lo:lo+batch_size] for v in vals)
            if self.student:
                z=self.student.base_scores(xx,ss,hh,ee,tt,batch_size)
            else:
                from serve import checked_inputs
                args=checked_inputs(xx,ss,hh,ee,tt)
                neural,stats=self.cnn(*args[:2])
                tree=self.tree.inplace_predict(stats.numpy(),predict_type='margin')
                z=(neural.numpy()+.25*tree).astype('f4')
            out.append(self.reranker.predict(xx,ss,hh,ee,tt,z))
        return np.concatenate(out) if out else np.empty(0,'i8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('flows',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();configure()
    model=RankedClassifier()
    with np.load(a.flows,allow_pickle=False) as d:
        ids=model.predict(*(d[k] for k in ('X','s','header','events','tls_type')))
    if a.output:np.save(a.output,ids)
    else:print(json.dumps([model.classes[i] for i in ids],ensure_ascii=False))
