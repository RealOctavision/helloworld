"""Weak-service specialists and matched prototype experiment, still no tests."""
import os,subprocess,sys,tarfile,json,hashlib
from pathlib import Path
root=Path('/content/weak8');os.chdir(root)
assert all((root/'runs'/f'{scope}_{arm}_d7_r400/complete.json').exists() for scope in ['stats','packet','hybrid'] for arm in ['no_ipt','with_ipt'])
def run(args,log):
    with open(root/log,'w') as f:
        p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=root)
        for line in p.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        if p.wait():raise RuntimeError(f'{log} failed: {p.returncode}')
def archive(name,folder,filenames):
    dest=root/(name+'.tar.xz');temporary=root/(name+'.tar.xz.partial')
    with tarfile.open(temporary,'w:xz',preset=1) as t:
        for f in filenames:t.add(folder/f,arcname=str(folder.relative_to(root)/f))
    temporary.replace(dest);print('BACKUP_READY',name,hashlib.file_digest(dest.open('rb'),'sha256').hexdigest(),flush=True)
for arm in ['with_ipt','no_ipt']:
    folder=root/'specialists'/arm
    if not (folder/'complete.json').exists():run([sys.executable,'-u','specialists.py','--arm',arm],'experts_'+arm+'.log')
    archive('experts_'+arm,folder,[p.name for p in folder.iterdir() if p.is_file()])
for arm in ['with_ipt','no_ipt']:
    for k in [1,4]:
        name=f'prototype{k}_{arm}';folder=root/'runs'/name
        if not (folder/'complete.json').exists():run([sys.executable,'-u','prototypes.py','--arm',arm,'--centers',str(k)],name+'.log')
        archive(name,folder,['protocol.json','model.pt','complete.json'])
    a=json.loads((root/'runs'/f'prototype1_{arm}/complete.json').read_text());b=json.loads((root/'runs'/f'prototype4_{arm}/complete.json').read_text())
    assert a['batch_order_sha256']==b['batch_order_sha256'],'Matched prototype controls must see exactly the same batches.'
print('STAGE2_COMPLETE',flush=True)
