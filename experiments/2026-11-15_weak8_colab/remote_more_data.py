"""Isolate more data for the statistical component; same eligible CNN pool."""
from pathlib import Path
import sys,subprocess,tarfile,json
H=Path('/content/weak8')
for arm in ['with_ipt','no_ipt']:
    name=f'stats_{arm}_d7_r400_cap100000';folder=H/'runs'/name
    if not (folder/'complete.json').exists():
        p=subprocess.Popen([sys.executable,'-u','experiment.py','--scope','stats','--arm',arm,'--cap','100000'],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:print(line,end='',flush=True)
        if p.wait():raise RuntimeError(name+' failed')
    protocol=json.loads((folder/'protocol.json').read_text())
    assert protocol['train_rows']==3388608 and protocol['train_ids_sha256']=='b91c54979d6e64d2eb02c56a247b8f5786dc15c356954a689cc0f0b35a9b0525'
    temporary=H/(name+'.partial')
    with tarfile.open(temporary,'w:xz',preset=1) as t:
        for f in ['model.ubj','protocol.json','screen.json','complete.json']:t.add(folder/f,arcname=name+'/'+f)
    temporary.replace(H/(name+'.tar.xz'));print('BACKUP_READY',name,flush=True)
print('MORE_DATA_COMPLETE',flush=True)
