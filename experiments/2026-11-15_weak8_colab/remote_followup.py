"""Finish the declared data/sampling ablations, then release final selection."""
from pathlib import Path
import sys,subprocess,json,tarfile
H=Path('/content/weak8')
assert all((H/'runs'/f'cat_{kind}_{arm}_d8_r600/complete.json').exists() for arm in ['no_ipt','with_ipt'] for kind in ['numeric','categorical'])
def run(name):
    p=subprocess.Popen([sys.executable,'-u',name],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:print(line,end='',flush=True)
    if p.wait():raise RuntimeError(name+' failed; final selection remains blocked')
for name in ['remote_more_data.py','remote_sampling.py','screen_continuations.py']:run(name)
folders=[p for p in (H/'runs').iterdir() if p.name.endswith('_cap100000') or p.name.startswith(('continued_','combo_'))]
archives=[];results={}
tmp=H/'followup_metadata.tar.gz.partial'
with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
    for folder in folders:
        assert (folder/'complete.json').exists();results[folder.name]=json.loads((folder/'complete.json').read_text())['selected']['macro_f1']
        for f in ['complete.json','protocol.json','screen.json']:
            if (folder/f).exists():t.add(folder/f,arcname=str((folder/f).relative_to(H)))
        if not folder.name.startswith('combo_'):archives.append(folder.name+'.tar.xz')
    for f in ['sampling.py','remote_sampling.py','screen_continuations.py','remote_more_data.py','remote_followup.py']:t.add(H/f,arcname=f)
tmp.replace(H/'followup_metadata.tar.gz')
manifest=dict(archives=archives,results=results,confirmation_accessed=False,all_declared_followups_complete=True)
(H/'followup_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(H/'selection_ready.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('FOLLOWUP_COMPLETE',json.dumps(results),flush=True)
