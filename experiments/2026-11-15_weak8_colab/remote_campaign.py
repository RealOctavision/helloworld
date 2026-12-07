"""Foreground Colab work, bounded stages, logs and downloadable backups."""
import os,subprocess,sys,time,tarfile,hashlib,json
from pathlib import Path
root=Path('/content/weak8');os.chdir(root)
for name in ['code.tar.gz','assets.tar.xz']:
    with tarfile.open(name) as t:t.extractall(root,filter='data')
def run(args,log):
    with open(root/log,'w') as f:
        p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,cwd=root)
        for line in p.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        if p.wait():raise RuntimeError(f'{log} failed: {p.returncode}')
if not (root/'data/ready.json').exists():run([sys.executable,'-u','prepare.py'],'prepare.log')
import numpy as np
expected=json.loads((root/'expected.json').read_text())
for split in ['selection','confirmation']:
    ids=np.load(root/'data'/split/'id.npy',mmap_mode='r');gh=np.load(root/'data'/split/'gh.npy',mmap_mode='r')
    assert len(ids)==expected[split]['rows'] and hashlib.sha256(ids.tobytes()).hexdigest()==expected[split]['ids_sha']
    assert hashlib.sha256(gh.tobytes()).hexdigest()==expected[split]['groups_sha']
for cap in [30000,100000]:
    ix=np.load(root/f'data/train/cap{cap}.npy');ids=np.load(root/'data/train/id.npy',mmap_mode='r')[ix]
    assert len(ids)==expected[f'train{cap}']['rows'] and hashlib.sha256(ids.tobytes()).hexdigest()==expected[f'train{cap}']['ids_sha']
print('EXACT_SPLIT_AND_TRAIN_ROWS_VERIFIED',flush=True)
for scope in ['hybrid','packet','stats']:
    for arm in ['with_ipt','no_ipt']:
        name=f'{scope}_{arm}_d7_r400';out=root/'runs'/name
        if (out/'complete.json').exists():continue
        run([sys.executable,'-u','experiment.py','--scope',scope,'--arm',arm],name+'.log')
        with tarfile.open(root/(name+'.tar.xz'),'w:xz',preset=1) as t:
            for filename in ['protocol.json','model.ubj','screen.json','complete.json']:t.add(out/filename,arcname=name+'/'+filename)
        print('BACKUP_READY',name,flush=True)
print('STAGE1_COMPLETE',flush=True)
