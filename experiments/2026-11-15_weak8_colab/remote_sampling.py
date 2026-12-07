"""One matched pair first; repeat without time only if it beats old best by.2pp."""
from pathlib import Path
import sys,subprocess,json,tarfile
H=Path('/content/weak8')
def pair(arm):
    results=[]
    for mode in ['uniform','sqrt']:
        name=f'continued_{mode}_{arm}';out=H/'runs'/name
        if not (out/'complete.json').exists():
            p=subprocess.Popen([sys.executable,'-u','sampling.py','--arm',arm,'--sampling',mode],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in p.stdout:print(line,end='',flush=True)
            if p.wait():raise RuntimeError(name+' failed')
        results.append(json.loads((out/'complete.json').read_text())['selected']['macro_f1'])
        with tarfile.open(H/(name+'.tar.xz.partial'),'w:xz',preset=1) as t:
            for f in ['model.pt','protocol.json','complete.json']:t.add(out/f,arcname=name+'/'+f)
        (H/(name+'.tar.xz.partial')).replace(H/(name+'.tar.xz'));print('BACKUP_READY',name,flush=True)
    return results
scores=pair('with_ipt');old=max(json.loads((H/'cache'/f'baseline_{kind}_with_ipt.json').read_text())['macro_f1'] for kind in ['mlp','position'])
if max(scores)>old+.002:pair('no_ipt')
else:print('NO_IPT_SAMPLING_SKIPPED: with-time pair did not beat old best by0.2pp',flush=True)
print('SAMPLING_COMPLETE',flush=True)
