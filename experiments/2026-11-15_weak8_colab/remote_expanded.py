"""Run matched data controls, recoverable backups, then fixed evaluation."""
from pathlib import Path
import sys,time,subprocess,json,tarfile
H=Path('/content/weak8');start=time.monotonic()
assert not (H/'frozen.json').exists()
def run(args):
    p=subprocess.Popen([sys.executable,'-u']+args,cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:print(line,end='',flush=True)
    if p.wait():raise RuntimeError(str(args)+' failed; final evaluation remains blocked')
def backup(name,files):
    tmp=H/(name+'.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for f in files:t.add(H/f,arcname=f)
    tmp.replace(H/name);print('EXPANDED_BACKUP',name,flush=True)
assert (H/'followup_manifest.json').exists()
scores={mode:json.loads((H/'runs'/f'continued_{mode}_with_ipt/complete.json').read_text())['selected']['macro_f1'] for mode in ['uniform','sqrt']}
mode=max(scores,key=scores.get)
(H/'expanded_plan.json').write_text(json.dumps(dict(sampling=mode,sampling_selection=scores,steps=16000,seed=8916,checkpoint='fixed final',confirmation_accessed=False),indent=2)+'\n')
archives=[];folders=[]
# Use the GPU for unchanged-data controls while the public corpus downloads.
for prefix,pool in [('expanded_control','train'),('expanded_data','train_augmented')]:
    if pool=='train_augmented':
        while not (H/'augmentation_manifest.json').exists():
            if time.monotonic()-start>7200:raise TimeoutError('Official data preparation incomplete')
            time.sleep(15)
    for arm in ['with_ipt','no_ipt']:
        name=prefix+'_'+arm;folder='runs/'+name;folders.append(folder)
        if not (H/folder/'complete.json').exists():
            run(['sampling.py','--arm',arm,'--sampling',mode,'--pool',pool,'--steps','16000','--seed','8916','--prefix',prefix,'--fixed-final'])
        archive=name+'.tar.gz';backup(archive,[folder+'/'+f for f in ['model.pt','protocol.json','complete.json']]);archives.append(archive)
for arm in ['with_ipt','no_ipt']:
    controls=[json.loads((H/'runs'/f'{p}_{arm}/protocol.json').read_text()) for p in ['expanded_control','expanded_data']]
    results=[json.loads((H/'runs'/f'{p}_{arm}/complete.json').read_text()) for p in ['expanded_control','expanded_data']]
    for key in ['starting_checkpoint_sha256','steps','seed','sampling','sample_prior','batch','lr','weight_decay','fixed_final']:assert controls[0][key]==controls[1][key],key
    assert results[0]['label_order_sha256']==results[1]['label_order_sha256']
    name=f'stats_{arm}_d7_r400_augmented';folder='runs/'+name;folders.append(folder)
    if not (H/folder/'complete.json').exists():run(['experiment.py','--scope','stats','--arm',arm,'--pool','train_augmented'])
    archive=name+'.tar.gz';backup(archive,[folder+'/'+f for f in ['model.ubj','protocol.json','screen.json','complete.json']]);archives.append(archive)
run(['screen_expanded.py'])
folders+=['runs/'+p.name for p in (H/'runs').glob('combo_expanded_*')]
files=['augmentation_manifest.json','orig_source.json','expanded_plan.json','PROTOCOL.md','sampling.py','screen_expanded.py','remote_expanded.py','prepare_augmentation.py','remote_expand.py']
for folder in folders:
    files += [folder+'/'+f for f in ['protocol.json','screen.json','complete.json'] if (H/folder/f).exists()]
backup('expanded_metadata.tar.gz',files)
(H/'expanded_manifest.json').write_text(json.dumps(dict(archives=archives,results={folder:json.loads((H/folder/'complete.json').read_text())['selected']['macro_f1'] for folder in folders},confirmation_accessed=False),indent=2)+'\n')
# The legacy bundle was assembled and verified earlier; restore only its readiness flag.
assert (H/'model_bundle/manifest.json').exists() and (H/'legacy_selection.tar.gz').exists()
(H/'legacy_ready.json').write_text(json.dumps(dict(restored_after_expanded_training=True))+'\n')
print('EXPANDED_ALL_COMPLETE',flush=True)
run(['remote_final.py'])
