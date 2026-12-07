"""Bounded depth7->9 control, after event probes and before freeze."""
from pathlib import Path
import subprocess,sys,tarfile,time,json,os,hashlib
import numpy as np
from core import dump,setup
from experiment import load,probe
from sampling import choose
H=Path('/content/weak8');setup(2);start=time.monotonic()
assert not (H/'frozen.json').exists()
while not (H/'events_experiments.tar.gz').exists():
    if time.monotonic()-start>7200:raise TimeoutError('Event probes incomplete')
    time.sleep(15)
cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
folders=[];decisions=[]
def archive(name,paths):
    tmp=H/(name+'.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for p in paths:t.add(p,arcname=str(p.relative_to(H)))
    if tmp.stat().st_size>60*1024**2:
        parts=[]
        with tmp.open('rb') as f:
            while chunk:=f.read(16*1024**2):
                pn=name+f'.part{len(parts):03d}';(H/pn).write_bytes(chunk);parts.append(dict(name=pn,sha256=hashlib.sha256(chunk).hexdigest()))
        dump(H/(name+'.parts.json'),dict(parts=parts,sha256=hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()))
    tmp.replace(H/name);print('DEPTH_BACKUP',name,flush=True)
for arm in ['with_ipt','no_ipt']:
    candidates=[]
    for p in (H/'runs').glob('*/screen.json'):
        protocol=json.loads((p.parent/'protocol.json').read_text());r=json.loads(p.read_text())['selected']
        if protocol.get('arm')==arm and protocol.get('pool')=='train_augmented' and protocol.get('depth')==7 and protocol.get('scope') in ['stats','visible'] and r.get('tree_weight',0)>0:
            candidates.append((r['macro_f1'],p.parent.name,protocol,r))
    _,control,protocol,rec=max(candidates,key=lambda v:v[0]);scope=protocol['scope'];cnn=rec['cnn'];name=f'{scope}_{arm}_d9_r400_augmented';tp=H/'runs'/name;folders.append(tp)
    decision=dict(arm=arm,scope=scope,cnn=cnn,depth7_control=control,control_probe=rec['macro_f1'],rule='highest development probe among depth7 augmented trees; fixed400 rounds/seed/data/weights, change max_depth only')
    decisions.append(decision);dump(H/'depth_decisions.json',decisions);print('DEPTH_CONTROL',decision,flush=True)
    if not (tp/'complete.json').exists():
        p=subprocess.Popen([sys.executable,'-u','experiment.py','--scope',scope,'--arm',arm,'--pool','train_augmented','--depth','9'],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:print(line,end='',flush=True)
        if p.wait():raise RuntimeError(name+' failed')
    pp=json.loads((tp/'protocol.json').read_text());oldtree=H/'runs'/protocol.get('tree_source',control);op=json.loads((oldtree/'protocol.json').read_text())
    assert pp['train_ids_sha256']==op['train_ids_sha256']
    assert {k:v for k,v in pp['params'].items() if k!='max_depth'}=={k:v for k,v in op['params'].items() if k!='max_depth'}
    tc=np.load(tp/'calibration_probe.npy');tv=np.load(tp/'selection_probe.npy')
    if cnn not in ['mlp','position']:
        cp=H/'runs'/f'{cnn}_{arm}';q=np.array(json.loads((cp/'protocol.json').read_text())['sample_prior']);cz=np.load(cp/'calibration_probe.npy');vz=np.load(cp/'selection_probe.npy')
        out=H/'runs'/('combo_'+cnn+'_'+name);folders.append(out);out.mkdir(exist_ok=True);rows=[]
        for weight in [.25,.5]:
            effective=np.exp((1-weight)*np.log(q)+weight*(-np.log(53)));effective/=effective.sum()
            r=choose((1-weight)*cz+weight*tc,(1-weight)*vz+weight*tv,cy,vy,prior,effective);r.update(cnn=cnn,tree_weight=weight);rows.append(r);print('DEPTH_BLEND',out.name,weight,100*r['macro_f1'],flush=True)
        best=max(rows,key=lambda r:r['macro_f1']);dump(out/'protocol.json',dict(**pp,cnn_source=cp.name,tree_source=tp.name))
        dump(out/'screen.json',dict(selected=best,candidates=rows));dump(out/'complete.json',dict(selected=best,confirmation_accessed=False))
        if not (out/'model.ubj').exists():os.link(tp/'model.ubj',out/'model.ubj')
    archive('depth_'+arm+'.tar.gz',[tp/f for f in ['model.ubj','protocol.json','screen.json','complete.json']])
paths=[p/f for p in folders for f in ['protocol.json','screen.json','complete.json']]
paths += [H/f for f in ['depth_decisions.json','remote_depth.py','PROTOCOL.md']]
archive('depth_metadata.tar.gz',paths);print('DEPTH_EXPERIMENTS_COMPLETE',flush=True)
