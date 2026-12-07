import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
from data import CACHE, HERE, CLASSES, FlowSet, dump
from network import DomainBase, Residual, Student, old_model, input_tensors
from serve import Classifier, configure

def export(name):
    base=DomainBase(int(name[1])) if name.startswith('g') else old_model(name)
    head=torch.load(CACHE/f'{name}_head.pt',weights_only=True)
    net=Residual(head['width'])
    net.load_state_dict(head['head'])
    model=Student(base,net,head['mix'],head['bias']).eval()
    d=FlowSet('valid')
    rows=np.linspace(0,len(d.y)-1,512,dtype='i8')
    batch=d.batch(rows)
    args=input_tensors(*batch)
    with torch.inference_mode():
        reference=model(*args)
        direct=base(*args[:2]).numpy()
        cached=np.load(CACHE/f'valid_{name}.npy',mmap_mode='r')[rows]
        maxdiff=float(np.max(np.abs(direct-cached)))
        if not np.allclose(direct,cached,atol=.01,rtol=.002):
            raise ValueError(f'{name} cached backbone disagrees with inference, max={maxdiff}')
        sample=tuple(x[:8] for x in args)
        methods={'forward':sample,'base_scores':sample[:2]}
        if name=='g3':methods['with_base']=sample
        traced=torch.jit.trace_module(model,methods,check_trace=False)
        assert torch.allclose(reference,traced(*args),rtol=.001,atol=.002)
        state=traced.state_dict()
        arrays={};keys=[]
        for k,p in state.items():
            a=p.detach().cpu().numpy().copy()
            if p.ndim>=2 and k.endswith('weight') and p.is_floating_point():
                dims=tuple(range(1,p.ndim))
                scale=np.maximum(np.max(np.abs(a),axis=dims,keepdims=True)/127,1e-12).astype('f4')
                arrays[k]=np.rint(a/scale).clip(-127,127).astype('i1')
                arrays[k+'__scale']=scale
                keys.append(k)
            else:arrays[k]=a
        for value in state.values():value.zero_()
        graph=BytesIO();torch.jit.save(traced,graph)
        weights=BytesIO();np.savez(weights,**arrays)
        meta=dict(name=name,classes=CLASSES,quantized=keys,storage='per-output int8; CPU FP32 inference',
                  inputs=['X','s','header','events','tls_type'],teacher='7 CNN + shared tree + reranker v2')
        dst=HERE/f'{name}.quicmodel'
        tmp=dst.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.writestr('model.json',json.dumps(meta).encode())
            z.writestr('graph.pt',graph.getvalue());z.writestr('weights.npz',weights.getvalue())
        exported=Classifier(tmp)
        ids=exported.predict(*batch)
        agree=float((ids==reference.argmax(1).numpy()).mean())
        assert agree>=.97,(name,agree)
        assert np.array_equal(ids[:17],exported.predict(*(v[:17] for v in batch),batch_size=1))
        tmp.replace(dst)
        dump(HERE/f'{name}_export.json',dict(bytes=dst.stat().st_size,reference_agreement_512=agree,
                                             maximum_cached_base_difference=maxdiff))
        print('packaged',name,dst.stat().st_size,agree,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=['g1','g3','compact','accurate'])
    a=p.parse_args()
    configure(4)
    for name in a.names:export(name)
