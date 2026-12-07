"""Fixed CNN-data x tree-data factorial; selection only, no training here."""
from pathlib import Path
import json,os
import numpy as np
from core import dump,setup
from experiment import load,probe
from sampling import choose
H=Path(__file__).resolve().parent;setup(2)
cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
for arm in ['with_ipt','no_ipt']:
    for cnn in ['expanded_control','expanded_data']:
        cp=H/'runs'/f'{cnn}_{arm}';q=np.array(json.loads((cp/'protocol.json').read_text())['sample_prior'])
        cz=np.load(cp/'calibration_probe.npy');vz=np.load(cp/'selection_probe.npy')
        for suffix in ['cap100000','augmented']:
            tp=H/'runs'/f'stats_{arm}_d7_r400_{suffix}';protocol=json.loads((tp/'protocol.json').read_text())
            name='combo_'+cnn+'_'+tp.name;out=H/'runs'/name;out.mkdir(exist_ok=True)
            if (out/'complete.json').exists():continue
            tc=np.load(tp/'calibration_probe.npy');tv=np.load(tp/'selection_probe.npy');rows=[]
            for weight in [.25,.5]:
                effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
                rec=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective)
                rec.update(cnn=cnn,tree_weight=weight);rows.append(rec)
                print('EXPANDED_BLEND',name,weight,100*rec['macro_f1'],flush=True)
            best=max(rows,key=lambda r:r['macro_f1'])
            dump(out/'protocol.json',dict(**protocol,cnn_source=cp.name,tree_source=tp.name,factorial='CNN data x tree data'))
            dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
            if not (out/'model.ubj').exists():os.link(tp/'model.ubj',out/'model.ubj')
print('EXPANDED_SCREEN_COMPLETE',flush=True)
