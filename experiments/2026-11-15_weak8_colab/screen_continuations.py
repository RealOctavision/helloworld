"""Only if continuation helps, test its fixed outputs with the best two trees."""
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
    paths=[H/'runs'/f'continued_{mode}_{arm}' for mode in ['uniform','sqrt']]
    if not all((p/'complete.json').exists() for p in paths):continue
    old=max(json.loads((H/'cache'/f'baseline_{kind}_{arm}.json').read_text())['macro_f1'] for kind in ['mlp','position'])
    if max(json.loads((p/'complete.json').read_text())['selected']['macro_f1'] for p in paths)<old+.0005:
        print('CONTINUATION_BLEND_SKIPPED',arm,flush=True);continue
    trees=[]
    for p in (H/'runs').glob('*/screen.json'):
        if p.parent.name.startswith('combo_'):continue
        protocol=json.loads((p.parent/'protocol.json').read_text());rec=json.loads(p.read_text())['selected']
        if protocol['arm']==arm and protocol.get('scope','hybrid')!='packet' and rec['tree_weight']>0:trees.append((rec['macro_f1'],p.parent,protocol))
    trees.sort(key=lambda r:r[0],reverse=True)
    for cnnpath in paths:
        cnn='continued_'+cnnpath.name.split('_')[1];q=np.array(json.loads((cnnpath/'protocol.json').read_text())['sample_prior']);cz=np.load(cnnpath/'calibration_probe.npy');vz=np.load(cnnpath/'selection_probe.npy')
        for _,treepath,protocol in trees[:2]:
            name='combo_'+cnn+'_'+treepath.name;out=H/'runs'/name;out.mkdir(exist_ok=True);tc=np.load(treepath/'calibration_probe.npy');tv=np.load(treepath/'selection_probe.npy');rows=[]
            for weight in [.25,.5]:
                effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
                rec=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective);rec.update(cnn=cnn,tree_weight=weight);rows.append(rec);print('CONTINUATION_BLEND',name,weight,100*rec['macro_f1'],flush=True)
            best=max(rows,key=lambda r:r['macro_f1']);dump(out/'protocol.json',dict(**protocol,continued_cnn=cnnpath.name,tree_source=treepath.name));dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
            filename='model.cbm' if 'catboost' in protocol else 'model.ubj'
            if not (out/filename).exists():os.link(treepath/filename,out/filename)
print('CONTINUATION_SCREEN_COMPLETE',flush=True)
