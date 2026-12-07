"""Bounded categorical-input experiment after the active ratio stage."""
from pathlib import Path
import sys,time,subprocess,tarfile,json
H=Path('/content/weak8')
def run(args):
    p=subprocess.Popen([sys.executable,'-u','categorical.py']+args,cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:print(line,end='',flush=True)
    if p.wait():raise RuntimeError('Categorical job failed')
start=time.monotonic()
while not all((H/'runs'/f'ratios_{arm}_d7_r400/complete.json').exists() for arm in ['with_ipt','no_ipt']):
    if time.monotonic()-start>2400:raise TimeoutError('Ratios predecessor did not finish')
    time.sleep(15)
pilot=H/'runs/cat_categorical_with_ipt_d8_r20_pilot'
if not (pilot/'complete.json').exists():run(['--arm','with_ipt','--kind','categorical','--rounds','20','--pilot'])
assert json.loads((pilot/'complete.json').read_text())['elapsed']<180,'Pilot too slow; reassess budget'
for arm in ['with_ipt','no_ipt']:
    for kind in ['numeric','categorical']:
        name=f'cat_{kind}_{arm}_d8_r600';folder=H/'runs'/name
        if not (folder/'complete.json').exists():run(['--arm',arm,'--kind',kind])
        temporary=H/(name+'.partial')
        with tarfile.open(temporary,'w:xz',preset=1) as t:
            for f in ['model.cbm','protocol.json','effective_params.json','screen.json','complete.json']:t.add(folder/f,arcname=name+'/'+f)
        temporary.replace(H/(name+'.tar.xz'));print('BACKUP_READY',name,flush=True)
    a=json.loads((H/'runs'/f'cat_numeric_{arm}_d8_r600/protocol.json').read_text());b=json.loads((H/'runs'/f'cat_categorical_{arm}_d8_r600/protocol.json').read_text())
    assert a['train_ids_sha256']==b['train_ids_sha256']
print('CATEGORICAL_COMPLETE',flush=True)
