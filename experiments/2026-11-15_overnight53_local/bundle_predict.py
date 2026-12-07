"""Portable first-30-packet inference; use the exported model_bundle directory."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import build_neural, corrected_predictions
from core import sha, setup


class Predictor:
    def __init__(self, bundle=None, track='no_ipt', device='cpu', threads=2):
        self.root=Path(bundle) if bundle else Path(__file__).resolve().parent
        self.manifest=json.loads((self.root/'bundle.json').read_text())
        if track not in self.manifest['models']:
            raise ValueError(f"Available tracks: {list(self.manifest['models'])}")
        rec=self.manifest['models'][track]
        checkpoint=self.root/rec['checkpoint'];bias_file=self.root/rec['bias']
        if sha(checkpoint)!=rec['checkpoint_sha256'] or sha(bias_file)!=rec['bias_sha256']:
            raise ValueError('Bundle checksum mismatch')
        setup(threads);self.device=device
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=build_neural(ck['config'])
        self.model.load_state_dict(ck['state'],strict=True)
        self.model.to(device).eval()
        self.bias=json.loads(bias_file.read_text())
        self.classes=self.manifest['classes']

    @staticmethod
    def canonical(x):
        x=np.asarray(x)
        if x.ndim!=3 or x.shape[1:]!=(3,30):
            raise ValueError('Expected shape [flows, 3, 30], channels IPT_ms, DIR, SIZE_bytes')
        if not np.issubdtype(x.dtype,np.number) or not np.isfinite(x).all():
            raise ValueError('Inputs must be finite numeric values')
        if not np.isin(x[:,1],[-1,0,1]).all():
            raise ValueError('DIR must be -1, 0 (padding), or +1')
        valid=x[:,1]!=0
        if np.any((x[:,0]<0)&valid) or np.any((x[:,2]<=0)&valid):
            raise ValueError('Valid packets need nonnegative IPT and positive SIZE')
        if np.any(x[:,2][valid]!=np.floor(x[:,2][valid])):
            raise ValueError('SIZE must be an integer number of UDP payload bytes')
        x=np.array(x,dtype='f4',copy=True)
        x[:,0]=np.clip(x[:,0],0,65000)
        x[:,0,0]=0
        x[:,2]=np.clip(x[:,2],1,1500)
        x*=valid[:,None,:]
        return x

    @torch.inference_mode()
    def predict(self,x,batch_size=1024):
        if batch_size<1:raise ValueError('batch_size must be positive')
        x=self.canonical(x);pred=[]
        for start in range(0,len(x),batch_size):
            part=x[start:start+batch_size]
            logits=self.model(torch.as_tensor(part,device=self.device)).cpu().numpy()
            # Match evaluation exactly: saved decision biases use float64 in NumPy.
            pred.append(corrected_predictions(logits,self.bias,part,np.arange(len(part))))
        return np.concatenate(pred).astype('i2') if pred else np.empty(0,dtype='i2')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',help='NumPy .npy, shape N x 3 x 30')
    p.add_argument('--output',required=True,help='Output CSV, input row order preserved')
    p.add_argument('--track',default='no_ipt')
    p.add_argument('--device',default='cpu',choices=['cpu','mps','cuda'])
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=1024)
    a=p.parse_args();model=Predictor(track=a.track,device=a.device,threads=a.threads)
    x=np.load(a.input,allow_pickle=False,mmap_mode='r');pred=model.predict(x,a.batch_size)
    with open(a.output,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['input_row','class_id','service'])
        w.writerows((i,int(c),model.classes[c]) for i,c in enumerate(pred))
    print(json.dumps(dict(rows=len(pred),track=a.track,output=a.output),ensure_ascii=False))


if __name__=='__main__':main()
