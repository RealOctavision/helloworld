"""Train the same 400-round flow-statistics classifier using 51 training targets."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import xgboost as xgb

ROOT=Path(__file__).resolve().parent
SRC=Path(os.environ.get('MERGED51_INPUT',ROOT.parent/'2026-11-18_final_headtohead'))/'train'
RECIPE=ROOT.parent/'2026-11-21_widehead_final'
sys.path.insert(0,str(RECIPE))
from features import stats69

class Batches(xgb.DataIter):
    def __init__(self,stats,labels,weights):
        self.stats=stats; self.labels=labels; self.weights=weights
        super().__init__(release_data=True)
    def reset(self):
        self.pos=0
    def next(self,feed):
        if self.pos>=len(self.labels):
            return False
        stop=min(self.pos+65536,len(self.labels))
        y=self.labels[self.pos:stop]
        feed(data=stats69(self.stats[self.pos:stop],'with_ipt'),label=y,weight=self.weights[y])
        self.pos=stop
        return True

def fit(device,threads):
    name=ROOT/'tree.ubj'
    if name.exists():return
    p=json.loads((RECIPE/'protocol.json').read_text())['tree']
    mapping=np.array(json.loads((ROOT/'labels.json').read_text())['mapping'])
    y=mapping[np.load(SRC/'y.npy',mmap_mode='r')]
    s=np.load(SRC/'s.npy',mmap_mode='r')
    counts=np.bincount(y,minlength=51);assert len(counts)==51 and counts.min()>0
    rate=(len(y)/(51*counts)).astype('f4')
    start=time.monotonic()
    print('Constructing 51-class training matrix',len(y),flush=True)
    data=xgb.QuantileDMatrix(Batches(s,y,rate),max_bin=128,nthread=threads)
    params=dict(p['params'],num_class=51,nthread=threads,device=device)
    model=xgb.Booster(params,[data])
    partial=ROOT/'tree_checkpoint.ubj'
    if partial.exists():
        model.load_model(partial);model.set_param(params)
    for i in range(model.num_boosted_rounds(),p['rounds']):
        model.update(data,i)
        if (i+1)%10==0 or i==0:
            print('Tree round',i+1,'elapsed',round(time.monotonic()-start),flush=True)
        if (i+1)%25==0:
            tmp=ROOT/'tree_writing.ubj';model.save_model(tmp);tmp.replace(partial)
    partial.replace(name)
    (ROOT/'tree.json').write_text(json.dumps(dict(rows=len(y),rounds=p['rounds'],support=counts.tolist(),params=params),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=6)
    args=parser.parse_args()
    fit(args.device,args.threads)
