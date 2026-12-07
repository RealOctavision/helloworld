from pathlib import Path
import sys,json,csv
import numpy as np
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'2026-11-15_overnight53_local'
sys.path.insert(0,str(OLD))
from core import metric
from evaluate import corrected_predictions

d={k:np.load(OLD/'data'/f'{k}.npy',mmap_mode='r') for k in ['X','y','month']}
ix=np.load(OLD/'data/selection_indices.npy');y=np.array(d['y'][ix]);x=d['X'][ix]
classes=json.loads((OLD/'data/manifest.json').read_text())['classes']
length=(x[:,1]!=0).sum(1);groups=np.searchsorted([8,16,29],length)
weak=['google-drive','google-docs','google-translate','google-imasdk','usercentrics','facebook-messenger','dm-de','google-fonts']
report={};rows=[]
for arm in ['no_ipt','with_ipt']:
    name=f'public_trainbn_mlp_medium30k_{arm}_s815'
    z=np.load(OLD/'full_selection'/name/'logits.npy',mmap_mode='r')
    bias=json.loads((OLD/'model_bundle'/f'single_{arm}'/'bias.json').read_text())
    pred=corrected_predictions(z,bias,d['X'],ix);m=metric(y,pred);services={}
    for name in weak:
        c=classes.index(name);a=y==c;fn=a&(pred!=c);fp=(pred==c)&(~a)
        destinations=np.bincount(pred[fn],minlength=53);origins=np.bincount(y[fp],minlength=53)
        entry=dict(support=int(a.sum()),precision=m['precision'][c],recall=m['recall'][c],f1=m['f1'][c],
            median_length=float(np.median(length[a])),short_fraction=float((length[a]<=8).mean()),
            false_negative_targets=[dict(service=classes[j],rows=int(destinations[j])) for j in np.argsort(-destinations)[:5] if destinations[j]],
            false_positive_sources=[dict(service=classes[j],rows=int(origins[j])) for j in np.argsort(-origins)[:5] if origins[j]],length_groups=[])
        for g in range(4):
            k=groups==g;mm=metric(y[k],pred[k]);entry['length_groups'].append(dict(group=g,support=mm['support'][c],precision=mm['precision'][c],recall=mm['recall'][c],f1=mm['f1'][c]))
        services[name]=entry
        rows.append([arm,name,entry['support'],100*entry['precision'],100*entry['recall'],100*entry['f1'],entry['median_length'],100*entry['short_fraction']])
    report[arm]=dict(split='full selection only',macro_f1=m['macro_f1'],services=services)
(HERE/'weak_selection.json').write_text(json.dumps(report,indent=2)+'\n')
with (HERE/'weak_selection.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['arm','service','support','precision_pct','recall_pct','f1_pct','median_packets','at_most8_pct']);w.writerows(rows)
print(json.dumps(report,indent=2))
