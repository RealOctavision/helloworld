"""Last bounded input-interaction ablation if validation remains below91%.

91% here is a development-screen trigger, not the user goal or a test claim:
novel-pattern validation has an easier composition than original confirmation.
"""
from pathlib import Path
import os,sys,subprocess,json,tarfile
root=Path('/content/weak8');os.chdir(root)
paths=list((root/'runs').glob('*/complete.json'))+list((root/'specialists').glob('*/complete.json'))
assert all((root/'runs'/f'prototype{k}_{arm}/complete.json').exists() for k in [1,4] for arm in ['no_ipt','with_ipt'])
best=max(json.loads(p.read_text())['selected']['macro_f1'] for p in paths)
if best>=.91:print('RATIOS_SKIPPED_VALIDATION_STRONG',best,flush=True)
else:
    with tarfile.open(root/'ratio_code.tar.gz') as t:t.extractall(root,filter='data')
    for arm in ['with_ipt','no_ipt']:
        name=f'ratios_{arm}_d7_r400';folder=root/'runs'/name
        if not (folder/'complete.json').exists():
            with (root/(name+'.log')).open('w') as f:
                p=subprocess.Popen([sys.executable,'-u','experiment.py','--scope','ratios','--arm',arm],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=root)
                for line in p.stdout:print(line,end='',flush=True);f.write(line);f.flush()
                if p.wait():raise RuntimeError(name+' failed')
        temporary=root/(name+'.partial')
        with tarfile.open(temporary,'w:xz',preset=1) as t:
            for f in ['protocol.json','model.ubj','screen.json','complete.json']:t.add(folder/f,arcname=name+'/'+f)
        temporary.replace(root/(name+'.tar.xz'));print('BACKUP_READY',name,flush=True)
print('STAGE3_COMPLETE',flush=True)
