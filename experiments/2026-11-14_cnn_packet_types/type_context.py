"""Descriptive type composition only; never changes the frozen model or decision."""
from pathlib import Path
import json
import numpy as np

O=Path(__file__).resolve().parent;p=json.loads((O/'protocol.json').read_text())
classes=json.loads((O/'prepared/manifest.json').read_text())['classes']
google=np.array([c=='youtube' or c.startswith('google-') for c in classes])
assert google.sum()==15 and not google[classes.index('discord')]
def shares(path):
    z=np.load(path);x=z['X'];q=z['qp'];y=z['y'];early=((q&2!=0)&(x[:,1]!=0)).any(1)
    return np.array([early[y==c].mean() for c in range(20)]),float(early.mean())
source={m:np.mean([shares(O/f'prepared/train_{m}_s{s}.npz')[0] for s in p['seeds']],axis=0) for m in p['train_months']}
out={}
for m,target in p['evaluations']:
    v,overall=shares(O/f'prepared/eval_{target}.npz');b=source[m]
    out[f'{m}_{target}']={'source_class_balanced_0rtt_share':float(b.mean()),'target_class_balanced_0rtt_share':float(v.mean()),'target_natural_0rtt_share':overall,'source_google_service_mean':float(b[google].mean()),'target_google_service_mean':float(v[google].mean()),'source_non_google_service_mean':float(b[~google].mean()),'target_non_google_service_mean':float(v[~google].mean()),'mean_absolute_service_share_change_pp':float(abs(v-b).mean()*100),'services':{c:{'source':float(b[i]),'target':float(v[i]),'difference_pp':float((v[i]-b[i])*100)} for i,c in enumerate(classes)}}
(O/'type_context.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:{a:b for a,b in v.items() if a!='services'} for k,v in out.items()},indent=2))
