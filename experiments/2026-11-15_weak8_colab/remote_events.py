"""Visible first30 type-sequence trials, before final candidate review/freeze."""
from pathlib import Path
import subprocess,sys,tarfile,time,json,os
import numpy as np
from core import dump,setup
from experiment import load,probe
from sampling import choose
H=Path('/content/weak8');assert not (H/'frozen.json').exists();setup(2);start=time.monotonic()
while not (H/'events_ready.json').exists():
    if time.monotonic()-start>5400:raise TimeoutError('Event preparation incomplete')
    time.sleep(15)
folders=[]
for scope in ['events_first30','events_full']:
    for arm in ['with_ipt','no_ipt']:
        name='context_'+scope+'_'+arm;p=H/'runs'/name;folders.append(p)
        if not (p/'complete.json').exists():
            cmd=subprocess.Popen([sys.executable,'-u','context_train.py','--scope',scope,'--arm',arm],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in cmd.stdout:print(line,end='',flush=True)
            if cmd.wait():raise RuntimeError(name+' failed')
cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
for arm in ['with_ipt','no_ipt']:
    for cnn,scope in [('context_events_first30','stats'),('context_events_first30','visible'),('context_stats','stats'),('context_visible','visible'),('context_events_full','visible')]:
        cp=H/'runs'/f'{cnn}_{arm}';q=np.array(json.loads((cp/'protocol.json').read_text())['sample_prior']);cz=np.load(cp/'calibration_probe.npy');vz=np.load(cp/'selection_probe.npy')
        tp=H/'runs'/f'{scope}_{arm}_d7_r400_augmented';protocol=json.loads((tp/'protocol.json').read_text());out=H/'runs'/('combo_'+cnn+'_'+tp.name);folders.append(out);out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        tc=np.load(tp/'calibration_probe.npy');tv=np.load(tp/'selection_probe.npy');rows=[]
        for weight in [.25,.5]:
            effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
            r=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective);r.update(cnn=cnn,tree_weight=weight);rows.append(r);print('EVENT_BLEND',out.name,weight,100*r['macro_f1'],flush=True)
        best=max(rows,key=lambda r:r['macro_f1']);dump(out/'protocol.json',dict(**protocol,cnn_source=cp.name,tree_source=tp.name,cnn_context_scope=json.loads((cp/'protocol.json').read_text())['scope']))
        dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
        if not (out/'model.ubj').exists():os.link(tp/'model.ubj',out/'model.ubj')
np.savez_compressed(H/'reference_events_sample.npz',e=np.load(H/'data/reference/e.npy',mmap_mode='r')[:4096],id=np.load(H/'data/reference/id.npy',mmap_mode='r')[:4096])
with tarfile.open(H/'events_experiments.tar.gz.partial','w:gz',compresslevel=1) as t:
    for p in folders:
        for f in ['model.pt','protocol.json','screen.json','complete.json']:
            if (p/f).exists():t.add(p/f,arcname=str((p/f).relative_to(H)))
    for f in ['events_ready.json','reference_events_sample.npz','prepare_events.py','context_model.py','context_train.py','remote_events.py','features.py','PROTOCOL.md']:t.add(H/f,arcname=f)
(H/'events_experiments.tar.gz.partial').replace(H/'events_experiments.tar.gz');print('EVENT_EXPERIMENTS_COMPLETE',flush=True)
