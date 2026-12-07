"""Read ordinary and mixed-precision 53-service artifacts with the same prediction API."""
import argparse,json,zipfile
from io import BytesIO
import numpy as np
import torch
try:
    from _canonical_runtime import AppClassifier as Original,configure_cpu
except ModuleNotFoundError:
    from predict import AppClassifier as Original,configure_cpu

def unpack(data,bits,total):
    if bits not in (2,3,4,5,6,8) or data.dtype!=np.uint8 or data.size!=(total*bits+7)//8:raise ValueError('Invalid packed weight dimensions')
    arr=np.unpackbits(data,bitorder='little',count=total*bits).reshape(total,bits)
    code=arr@np.left_shift(1,np.arange(bits,dtype='i4'))
    return code.astype('f4')-((1<<(bits-1))-1)

class AppClassifier(Original):
    def __init__(self,path):
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read('model.json'))
            if 'precision_layout' not in meta:
                super().__init__(path);return
            self.meta=meta;self.net=torch.jit.load(BytesIO(z.read('graph.pt')),map_location='cpu').eval()
            with np.load(BytesIO(z.read('weights.npz')),allow_pickle=False) as data:
                state={}
                for name,param in self.net.state_dict().items():
                    if name in meta['precision_layout']:
                        layout=meta['precision_layout'][name]
                        if isinstance(layout,list):
                            per=param.numel()//param.shape[0];step=meta['precision_group_rows'];pieces=[];pos=0
                            if len(layout)!=(param.shape[0]+step-1)//step:raise ValueError('Invalid precision group count')
                            for j,bits in enumerate(layout):
                                size=min(step,param.shape[0]-j*step)*per;length=(size*bits+7)//8
                                pieces.append(unpack(data[name][pos:pos+length],bits,size));pos+=length
                            if pos!=len(data[name]):raise ValueError('Invalid final packed weight length')
                            quant=np.concatenate(pieces)
                        else:quant=unpack(data[name],layout,param.numel())
                        value=quant.reshape(tuple(param.shape))*data[name+'__scale']
                    else:value=data[name]
                    state[name]=torch.from_numpy(value.copy()).to(param.dtype)
                self.net.load_state_dict(state,strict=True)
            self.classes=meta['classes']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('model');parser.add_argument('input');parser.add_argument('output')
    a=parser.parse_args();configure_cpu()
    with np.load(a.input,allow_pickle=False) as x:np.save(a.output,AppClassifier(a.model).predict(x['X'],x['s']))
