"""Allocate the same byte budget in output-channel groups under matched sensitivity objectives."""
from precision import BITS, sensitivity, quantize, pack, layout
from slim import AppClassifier, package_for, D
from shared import P, read, measure, setup, dump, threadpool_limits
from sequence import source
from io import BytesIO
from pathlib import Path
import numpy as np
import json, os, sys, zipfile

def fit(mode,parent='distilled_tuned_boundary',step=16):
    folder=D/(parent+'_group_'+mode)
    folder.mkdir(exist_ok=True)
    if (folder/'results.json').exists():return
    source_model=package_for(parent)
    net=AppClassifier(source_model)
    state={k:v.detach().numpy() for k,v in net.net.state_dict().items()}
    names=net.meta['quantized'];imp=sensitivity(parent,names,mode) if mode!='mse' else {}
    with zipfile.ZipFile(source_model) as z:graph=z.read('graph.pt')
    costs=[];sizes=[];blocks=[];coded={}
    for k in names:
        tensor=state[k]
        if k in imp:
            weight=imp[k]+max(1.e-12,.03*imp[k].mean())
        else:weight=np.full_like(tensor,1/(np.mean(tensor*tensor)+1.e-8))
        for i in range(0,len(tensor),step):
            w=tensor[i:i+step];g=weight[i:i+step];key=(k,i)
            blocks.append(key);sizes.append(w.size);cost=[]
            for bits in BITS:
                code,sc,c=quantize(w,bits,g);coded[key,bits]=(pack(code,bits),sc);cost.append(c)
            costs.append(cost)
    ix,x,s,_=source('valid');truth=read(P/'cache/valid','y')
    rng=np.random.default_rng(18922);pilot=np.sort(rng.choice(len(ix),14000,False));options=[]
    for avg in (2.4,2.62,2.76,2.88,3.0,3.13,3.24,3.36,3.5,3.68,3.84):
        picks=layout(costs,sizes,avg);by={};arrays={}
        for (k,i),b in zip(blocks,picks):by.setdefault(k,[]).append((i,b))
        for k,a in state.items():
            if k in by:
                buf,sc=zip(*(coded[(k,i),b] for i,b in by[k]))
                arrays[k]=np.concatenate(buf);arrays[k+'__scale']=np.concatenate(sc)
            else:arrays[k]=a.astype('f2') if k.endswith('.leaf') or k=='leaf' else a
        meta=dict(net.meta,precision_layout={k:[b for i,b in val] for k,val in by.items()},precision_group_rows=step,
                  runtime='FP32 inference from bit-packed signed per-channel weights')
        buf=BytesIO();np.savez(buf,**arrays)
        tag=f'{parent}_bits_group_{mode}{round(avg*100)}';path=folder/(tag+'.quicmodel')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            z.writestr('model.json',json.dumps(meta));z.writestr('graph.pt',graph,compress_type=zipfile.ZIP_LZMA);z.writestr('weights.npz',buf.getvalue())
        if path.stat().st_size>850000 and len(options)>1:continue
        model=AppClassifier(path);v=measure(truth[pilot],model.predict(x[ix[pilot]],s[ix[pilot]]))
        options.append(dict(tag=tag,average=avg,bytes=path.stat().st_size,acc=v['accuracy'],f1=v['macro_f1']))
    eligible=[v for v in options if v['bytes']<850000]
    assert eligible
    win=max(eligible,key=lambda a:(a['acc'],a['f1']));tag=win['tag'];target=D/(tag+'.quicmodel')
    if not target.exists():os.link(folder/target.name,target)
    model=AppClassifier(target);p=np.concatenate([model.predict(x[a],s[a]) for a in np.array_split(ix,80)])
    full=measure(truth,p);dump(D/(tag+'.done.json'),dict(bytes=win['bytes'],full_dev_accuracy=full['accuracy'],full_dev_macro_f1=full['macro_f1'],parent=parent,pilot=win,mode=mode))
    dump(folder/'results.json',dict(policy='highest 14k pilot accuracy below 850000 bytes, full 240k validation',mode=mode,rows_per_group=step,final=tag,options=options,full=full))
    print('group precision',mode,win['bytes'],full['accuracy'],flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):fit(sys.argv[1])
