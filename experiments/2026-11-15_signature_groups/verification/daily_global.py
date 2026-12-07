"""Matched daily-batch baseline prompted by the missing global-on-ensemble control."""
from pathlib import Path
import json,sys
import numpy as np
V=Path(__file__).resolve().parent; H=V.parent; sys.path.insert(0,str(H))
import adapt as A
from explore import load
out={}
for month,target in [(202501,202504),(202407,202410),(202503,202504)]:
    ev=dict(np.load(A.C/f'prepared/eval_{target}.npz')); val=dict(np.load(A.C/f'prepared/val_{month}.npz'))
    rows=[]
    for seed in range(801,806):
        p=load(month,seed,'raw',val)*load(month,seed,'drop_long',val);p/=p.sum(1,keepdims=True)
        pred=np.empty(len(p),np.int64)
        for day in np.unique(ev['day']):
            mask=ev['day']==day;pred[mask]=A.em_global(p[mask])[0].argmax(1)
        rows.append(A.macro_f1(ev['y'],pred)[0])
    out[f'{month}->{target}']={'per_seed':rows,'mean':float(np.mean(rows))}
    (V/'daily_global.json').write_text(json.dumps(out,indent=2)+'\n')
    print(month,out[f'{month}->{target}'],flush=True)
