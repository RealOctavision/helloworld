import json,time
import numpy as np
import torch
from core import *
setup(4)
x=np.array(np.load(DATA/'X.npy',mmap_mode='r')[:1024],dtype='f4')
rows=[]
for dev,bs in [('cpu',128),('mps',128),('mps',512)]:
    if dev=='mps' and not torch.backends.mps.is_available():continue
    m=Classifier().to(dev).train();opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    xx=torch.tensor(x[:bs],device=dev);y=torch.arange(bs,device=dev)%53
    for i in range(13):
        if i==3:
            if dev=='mps':torch.mps.synchronize()
            t=time.monotonic()
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(xx),y);loss.backward();opt.step()
    if dev=='mps':torch.mps.synchronize()
    elapsed=(time.monotonic()-t)/10
    r=dict(device=dev,batch=bs,sec_per_update=elapsed,loss=float(loss.detach().cpu()),finite=bool(torch.isfinite(loss)))
    rows.append(r);print(r,flush=True)
    del m,opt,xx,y
    if dev=='mps':torch.mps.empty_cache()
dump(HERE/'device_benchmark.json',rows)
