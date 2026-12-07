"""Same expanded data/16k updates; isolate class sampling and observed coverage."""
from pathlib import Path
import subprocess,sys,tarfile,time,json,os
import numpy as np
from core import dump,setup
from experiment import load,probe
from sampling import choose
H=Path('/content/weak8');setup(2);start=time.monotonic()
assert not (H/'frozen.json').exists()
while not (H/'depth_metadata.tar.gz').exists():
    if time.monotonic()-start>7200:raise TimeoutError('Depth controls incomplete')
    time.sleep(15)
cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum();folders=[]
def run(args):
    p=subprocess.Popen([sys.executable,'-u']+args,cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:print(line,end='',flush=True)
    if p.wait():raise RuntimeError(str(args)+' failed')
for arm in ['with_ipt','no_ipt']:
    cp=H/'runs'/f'expanded_uniform_{arm}';folders.append(cp)
    if not (cp/'complete.json').exists():run(['sampling.py','--arm',arm,'--sampling','uniform','--pool','train_augmented','--steps','16000','--seed','8916','--prefix','expanded_uniform','--fixed-final'])
    control=json.loads((H/'runs'/f'expanded_data_{arm}/protocol.json').read_text());p=json.loads((cp/'protocol.json').read_text())
    for key in ['train_ids_sha256','starting_checkpoint_sha256','steps','seed','batch','lr','weight_decay','fixed_final']:assert p[key]==control[key],key
    candidates=[]
    for path in (H/'runs').glob('*/screen.json'):
        p=json.loads((path.parent/'protocol.json').read_text());r=json.loads(path.read_text())['selected']
        if p.get('arm')==arm and p.get('pool')=='train_augmented' and p.get('scope') in ['stats','visible'] and r.get('tree_weight',0)>0:candidates.append((r['macro_f1'],p))
    _,tp_spec=max(candidates,key=lambda r:r[0]);tp=H/'runs'/tp_spec.get('tree_source',f'{tp_spec["scope"]}_{arm}_d{tp_spec["depth"]}_r400_augmented');tp_spec=json.loads((tp/'protocol.json').read_text())
    tc=np.load(tp/'calibration_probe.npy');tv=np.load(tp/'selection_probe.npy')
    for cnn in ['expanded_uniform','expanded_data']:
        cp=H/'runs'/f'{cnn}_{arm}';q=np.array(json.loads((cp/'protocol.json').read_text())['sample_prior']);cz=np.load(cp/'calibration_probe.npy');vz=np.load(cp/'selection_probe.npy')
        out=H/'runs'/('combo_'+cnn+'_'+tp.name);folders.append(out);out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        rows=[]
        for weight in [.25,.5]:
            effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
            r=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective);r.update(cnn=cnn,tree_weight=weight);rows.append(r);print('UNIFORM_BLEND',out.name,weight,100*r['macro_f1'],flush=True)
        best=max(rows,key=lambda r:r['macro_f1']);dump(out/'protocol.json',dict(**tp_spec,cnn_source=cp.name,tree_source=tp.name))
        dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
        if not (out/'model.ubj').exists():os.link(tp/'model.ubj',out/'model.ubj')
run(['sample_coverage.py'])
with tarfile.open(H/'uniform_experiments.tar.gz.partial','w:gz',compresslevel=1) as t:
    for p in folders:
        for f in ['model.pt','protocol.json','screen.json','complete.json']:
            if (p/f).exists():t.add(p/f,arcname=str((p/f).relative_to(H)))
    for f in ['sample_coverage.json','sample_coverage.py','remote_uniform.py','sampling.py','PROTOCOL.md']:t.add(H/f,arcname=f)
(H/'uniform_experiments.tar.gz.partial').replace(H/'uniform_experiments.tar.gz');print('UNIFORM_EXPERIMENTS_COMPLETE',flush=True)
