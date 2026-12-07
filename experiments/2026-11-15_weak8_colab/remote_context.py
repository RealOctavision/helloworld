"""Train four matched joint models before any confirmation is opened."""
from pathlib import Path
import subprocess,sys,tarfile
H=Path('/content/weak8');assert not (H/'frozen.json').exists();folders=[]
for scope in ['stats','visible']:
    for arm in ['with_ipt','no_ipt']:
        name='context_'+scope+'_'+arm;p=H/'runs'/name;folders.append(p)
        if not (p/'complete.json').exists():
            cmd=subprocess.Popen([sys.executable,'-u','context_train.py','--scope',scope,'--arm',arm],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in cmd.stdout:print(line,end='',flush=True)
            if cmd.wait():raise RuntimeError(name+' failed')
        with tarfile.open(H/(name+'.tar.gz.partial'),'w:gz',compresslevel=1) as t:
            for f in ['model.pt','protocol.json','screen.json','complete.json']:t.add(p/f,arcname='runs/'+name+'/'+f)
        (H/(name+'.tar.gz.partial')).replace(H/(name+'.tar.gz'));print('CONTEXT_BACKUP',name,flush=True)
with tarfile.open(H/'context_metadata.tar.gz.partial','w:gz') as t:
    for p in folders:
        for f in ['protocol.json','screen.json','complete.json']:t.add(p/f,arcname=str((p/f).relative_to(H)))
    for f in ['context_model.py','context_train.py','remote_context.py','PROTOCOL.md']:t.add(H/f,arcname=f)
(H/'context_metadata.tar.gz.partial').replace(H/'context_metadata.tar.gz');print('CONTEXT_ALL_COMPLETE',flush=True)
