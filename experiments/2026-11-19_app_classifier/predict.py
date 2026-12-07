"""Standalone runtime for the packaged classifiers. Requires only torch and numpy."""
import argparse
from io import BytesIO
import json
import platform
from pathlib import Path
import zipfile
import numpy as np
import torch

def configure_cpu(threads=2):
    torch.set_num_threads(threads)
    if platform.system()=="Darwin" and platform.machine()=="arm64":
        torch.backends.nnpack.set_flags(False)

class AppClassifier:
    def __init__(self,path):
        with zipfile.ZipFile(path) as z:
            self.meta=json.loads(z.read("model.json"))
            self.net=torch.jit.load(BytesIO(z.read("graph.pt")),map_location="cpu").eval()
            with np.load(BytesIO(z.read("weights.npz")),allow_pickle=False) as weights:
                state={}
                for name,param in self.net.state_dict().items():
                    value=torch.from_numpy(weights[name].copy())
                    if name in self.meta["quantized"]:
                        scale=torch.from_numpy(weights[name+"__scale"].copy())
                        value=value.float()*scale
                    state[name]=value.to(dtype=param.dtype)
                self.net.load_state_dict(state,strict=True)
        self.classes=self.meta['classes']

    @torch.inference_mode()
    def predict(self,ppi,flowstats,batch_size=512):
        ppi=np.asarray(ppi);flowstats=np.asarray(flowstats)
        if ppi.ndim!=3 or ppi.shape[1:]!=(3,30) or flowstats.shape!=(len(ppi),37) or batch_size<1:
            raise ValueError("Expected canonical PPI [N,3,30], flow statistics [N,37] and positive batch size")
        predictions=[]
        for i in range(0,len(ppi),batch_size):
            x=np.ascontiguousarray(ppi[i:i+batch_size],dtype='f4');s=np.ascontiguousarray(flowstats[i:i+batch_size],dtype='f4')
            if (not np.isfinite(x).all() or not np.isfinite(s).all() or (s<0).any() or
                not np.isin(x[:,1],[-1,0,1]).all() or (x[:,2]<0).any() or (x[:,2]>1500).any() or
                (x[:,2]!=np.floor(x[:,2])).any() or (x[:,0]<0).any() or (x[:,0]>65000).any()):
                raise ValueError("Invalid direction, packet size, timing, or flow counters")
            if not x.flags.writeable:x=x.copy()
            if not s.flags.writeable:s=s.copy()
            predictions.append(self.net(torch.from_numpy(x),torch.from_numpy(s)).argmax(1).numpy())
        return np.concatenate(predictions) if predictions else np.empty(0,'i8')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('flows',type=Path,help='NPZ with X [N,3,30] and s [N,37]');p.add_argument('output',type=Path,help='write integer label indices as .npy')
    a=p.parse_args();configure_cpu();model=AppClassifier(a.model)
    with np.load(a.flows,allow_pickle=False) as f:np.save(a.output,model.predict(f['X'],f['s']))
