"""Run a packaged QUIC student with Python, NumPy and PyTorch only."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

def configure(threads=2):
    torch.set_num_threads(threads)
    if hasattr(torch.backends,'nnpack'):
        torch.backends.nnpack.set_flags(False)

def checked_inputs(x,stats,h,e,t):
    allowed=h[:,[0,1,2,3,5,6,7,8]]
    if (not all(np.isfinite(v).all() for v in (x,stats,allowed,e,t)) or (stats<0).any()
            or not np.isin(x[:,1],[-1,0,1]).all() or (x[:,2]<0).any() or (x[:,2]>1500).any()
            or (x[:,2]!=np.floor(x[:,2])).any() or (x[:,0]<0).any() or (x[:,0]>65000).any()
            or (allowed<0).any() or (allowed>2**32-1).any() or (allowed!=np.floor(allowed)).any()
            or (e<0).any() or (e>255).any() or (e!=np.floor(e)).any()
            or (t<0).any() or (t!=np.floor(t)).any() or (t[:,:21]>1).any() or (t[:,21:]>255).any()):
        raise ValueError('Invalid QUIC input values.')
    return [torch.from_numpy(np.array(v,dtype=dt,order='C',copy=True)) for v,dt in
          ((x,'f4'),(stats,'f4'),(allowed,'i8'),(e,'f4'),(t,'f4'))]


def block_weight(packed,scales,shape,bits):
    width=shape[-1]
    columns=((width+63)//64)*64
    n=packed.size*2 if bits==4 else packed.size//3*4
    codes=np.empty(n,dtype='u1')
    if bits==4:
        codes[0::2]=packed & 15
        codes[1::2]=packed>>4
    elif bits==6:
        a,b,c=packed[0::3],packed[1::3],packed[2::3]
        codes[0::4]=a & 63
        codes[1::4]=(a>>6)|((b & 15)<<2)
        codes[2::4]=(b>>4)|((c & 3)<<4)
        codes[3::4]=c>>2
    else:
        raise ValueError('Unsupported weight bit width')
    unscaled=codes.reshape(-1,columns//64,64).astype('f4')-((1<<(bits-1))-1)
    weight=unscaled*scales.astype('f4')[:,:,None]
    return torch.from_numpy(np.ascontiguousarray(weight.reshape(-1,columns)[:,:width].reshape(shape)))


class Classifier:
    def __init__(self,path):
        with zipfile.ZipFile(path) as archive:
            self.meta=json.loads(archive.read('model.json'))
            graph=torch.jit.load(BytesIO(archive.read('graph.pt')),map_location='cpu').eval()
            state={}
            with np.load(BytesIO(archive.read('weights.npz')),allow_pickle=False) as weights:
                for key,param in graph.state_dict().items():
                    if key in self.meta.get('block_weights',{}):
                        value=block_weight(weights[key],weights[key+'__scale'],tuple(param.shape),self.meta['block_weights'][key])
                        state[key]=value.to(dtype=param.dtype)
                        continue
                    value=torch.from_numpy(weights[key].copy())
                    if key in self.meta['quantized']:
                        value=value.float()*torch.from_numpy(weights[key+'__scale'].copy())
                    state[key]=value.to(dtype=param.dtype)
            graph.load_state_dict(state,strict=True)
        preserve=['base_scores']
        if hasattr(graph,'with_base'):preserve.append('with_base')
        self.net=torch.jit.freeze(graph,preserved_attrs=preserve)
        self.classes=self.meta['classes']

    def predict(self,X,s,header,events,tls_type,batch_size=512):
        return self._run(X,s,header,events,tls_type,batch_size,False)

    def base_scores(self,X,s,header,events,tls_type,batch_size=512):
        return self._run(X,s,header,events,tls_type,batch_size,True)

    def predict_with_base(self,X,s,header,events,tls_type,batch_size=512):
        return self._run(X,s,header,events,tls_type,batch_size,'both')

    @torch.inference_mode()
    def _run(self,X,s,header,events,tls_type,batch_size,base_only):
        vals=list(map(np.asarray,(X,s,header,events,tls_type)))
        n=len(vals[0])
        if batch_size<1 or [v.shape for v in vals]!=[(n,3,30),(n,37),(n,9),(n,30),(n,42)]:
            raise ValueError('Expected X[N,3,30], s[N,37], header[N,9], events[N,30], tls_type[N,42].')
        out=[]; bases=[]
        for start in range(0,n,batch_size):
            x,stats,h,e,t=[v[start:start+batch_size] for v in vals]
            args=checked_inputs(x,stats,h,e,t)
            if base_only=='both':
                if hasattr(self.net,'with_base'):
                    logits,base=self.net.with_base(*args)
                else:
                    logits,base=self.net(*args),self.net.base_scores(*args[:2])
                out.append(logits.argmax(1).numpy())
                bases.append(base.numpy())
            elif base_only:
                out.append(self.net.base_scores(*args[:2]).numpy())
            else:
                out.append(self.net(*args).argmax(1).numpy())
        if base_only=='both':
            return (np.concatenate(out),np.concatenate(bases)) if out else (np.empty(0,'i8'),np.empty((0,len(self.classes)),'f4'))
        if out:return np.concatenate(out)
        return np.empty((0,len(self.classes)),'f4') if base_only else np.empty(0,'i8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('flows',type=Path)
    p.add_argument('--output',type=Path,help='optional .npy file for numeric class indices')
    a=p.parse_args()
    configure()
    model=Classifier(a.model)
    with np.load(a.flows,allow_pickle=False) as data:
        ids=model.predict(*(data[k] for k in ('X','s','header','events','tls_type')))
    if a.output:np.save(a.output,ids)
    else:print(json.dumps([model.classes[i] for i in ids],ensure_ascii=False))
