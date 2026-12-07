"""Compare low-bit storage of the two dominant fully connected matrices on validation."""
from io import BytesIO
import json
import zipfile
import numpy as np
from data import HERE,CACHE,FlowSet,dump
from fit import pattern,macro
from serve import configure,Classifier,block_weight

def pack(bits):
    path=HERE/'g1.quicmodel'
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('model.json'))
        graph=z.read('graph.pt')
        with np.load(BytesIO(z.read('weights.npz')),allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    meta['block_weights']={}
    for k in meta['quantized']:
        a=arrays[k]
        if a.ndim!=2 or a.size<250000:continue
        weight=a*arrays[k+'__scale']
        width=a.shape[-1]
        blocks=np.pad(weight,((0,0),(0,(-width)%64))).reshape(len(a),-1,64)
        limit=(1<<(bits-1))-1
        scale=np.maximum(np.max(np.abs(blocks),axis=2)/limit,1e-7).astype('f2')
        q=np.rint(blocks/scale.astype('f4')[:,:,None]).clip(-limit,limit).astype('i2')
        raw=(q+limit).astype('u1').ravel()
        if bits==4:
            packed=raw[0::2]|(raw[1::2]<<4)
        else:
            a0,b,c,d=raw[0::4],raw[1::4],raw[2::4],raw[3::4]
            packed=np.stack((a0|(b<<6),(b>>2)|(c<<4),(c>>4)|(d<<2)),1).ravel()
        restored=block_weight(packed,scale,weight.shape,bits).numpy()
        expected=(q*scale.astype('f4')[:,:,None]).reshape(len(a),-1)[:,:width]
        assert np.array_equal(restored,expected)
        arrays[k],arrays[k+'__scale']=packed,scale
        meta['block_weights'][k]=bits
    meta['storage']=f'{bits}-bit blockwise large matrices, remaining trained weights retain their original format; FP32 CPU inference'
    meta['name']=f'g1_q{bits}'
    weights=BytesIO();np.savez(weights,**arrays)
    dest=CACHE/f'g1_q{bits}.quicmodel'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('model.json',json.dumps(meta));z.writestr('graph.pt',graph);z.writestr('weights.npz',weights.getvalue())
    return dest

def main():
    configure(3);ds=FlowSet('valid')
    paths={'int8':HERE/'g1.quicmodel','q4':pack(4),'q6':pack(6)}
    models={k:Classifier(p) for k,p in paths.items()}
    preds={k:[] for k in models};ys=[]
    for rows in np.array_split(np.arange(len(ds.y)),120):
        xx=ds.x[ds.original(rows)]
        rows=rows[pattern(xx)%2!=0]
        batch=ds.batch(rows);ys.append(ds.y[rows])
        for k,m in models.items():preds[k].append(m.predict(*batch))
    truth=np.concatenate(ys)
    scores={k:macro(truth,np.concatenate(v)) for k,v in preds.items()}
    eligible=[k for k in paths if scores[k]>=scores['int8']-.0015]
    best=min(eligible,key=lambda k:paths[k].stat().st_size)
    if best!='int8':
        (HERE/'single_small.quicmodel').write_bytes(paths[best].read_bytes())
    dump(HERE/'bitwidth_selection.json',dict(selection_rows=len(truth),allowed_loss_pp=.15,
         selected=best,bytes={k:p.stat().st_size for k,p in paths.items()},f1=scores))
    print('bit widths',best,scores,flush=True)
if __name__=='__main__':main()
