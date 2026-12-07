"""One visible-header feature pair, matched to the augmented stats69 trees."""
from pathlib import Path
import subprocess,sys,tarfile,json,os
import numpy as np
from core import dump,setup
from experiment import load,probe
from sampling import choose
H=Path('/content/weak8');assert not (H/'frozen.json').exists();setup(2)
cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
folders=[]
for arm in ['with_ipt','no_ipt']:
    name=f'visible_{arm}_d7_r400_augmented';tp=H/'runs'/name;folders.append(tp)
    if not (tp/'complete.json').exists():
        p=subprocess.Popen([sys.executable,'-u','experiment.py','--scope','visible','--arm',arm,'--pool','train_augmented'],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:print(line,end='',flush=True)
        if p.wait():raise RuntimeError(name+' failed')
    with tarfile.open(H/(name+'.tar.xz.partial'),'w:xz',preset=1) as t:
        for f in ['model.ubj','protocol.json','screen.json','complete.json']:t.add(tp/f,arcname='runs/'+name+'/'+f)
    (H/(name+'.tar.xz.partial')).replace(H/(name+'.tar.xz'));print('VISIBLE_BACKUP',name,flush=True)
    protocol=json.loads((tp/'protocol.json').read_text());tc=np.load(tp/'calibration_probe.npy');tv=np.load(tp/'selection_probe.npy')
    for cnn in ['expanded_control','expanded_data']:
        cp=H/'runs'/f'{cnn}_{arm}';q=np.array(json.loads((cp/'protocol.json').read_text())['sample_prior']);cz=np.load(cp/'calibration_probe.npy');vz=np.load(cp/'selection_probe.npy')
        out=H/'runs'/('combo_'+cnn+'_'+name);out.mkdir(exist_ok=True);folders.append(out)
        if (out/'complete.json').exists():continue
        rows=[]
        for weight in [.25,.5]:
            effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
            rec=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective);rec.update(cnn=cnn,tree_weight=weight);rows.append(rec);print('VISIBLE_BLEND',out.name,weight,100*rec['macro_f1'],flush=True)
        best=max(rows,key=lambda r:r['macro_f1']);dump(out/'protocol.json',dict(**protocol,cnn_source=cp.name,tree_source=tp.name,observation='whole-flow plus visible QUIC fields'));dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
        if not (out/'model.ubj').exists():os.link(tp/'model.ubj',out/'model.ubj')
with tarfile.open(H/'visible_metadata.tar.gz.partial','w:gz',compresslevel=1) as t:
    for folder in folders:
        for f in ['protocol.json','screen.json','complete.json']:t.add(folder/f,arcname=str((folder/f).relative_to(H)))
    for f in ['visible_fields.json','prepare_visible.py','remote_visible.py','PROTOCOL.md']:t.add(H/f,arcname=f)
(H/'visible_metadata.tar.gz.partial').replace(H/'visible_metadata.tar.gz')
print('VISIBLE_ALL_COMPLETE',flush=True)
