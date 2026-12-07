"""Send a code-only archive. All pretrained and fitted weights stay on their original host."""
import hashlib
import re
import zipfile
from pathlib import Path
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime

ROOT=Path(__file__).resolve().parent
WIDE=ROOT.parent/'2026-11-21_widehead_final'
zfile=Path('/private/tmp/capstone_merged51_source_only.zip')
with zipfile.ZipFile(zfile,'w',zipfile.ZIP_DEFLATED) as z:
    for f in ('runner.py','core.py','context_model.py','fit_bias.py','features.py','protocol.json'):
        z.write(WIDE/f,WIDE.name+'/'+f)
    for f in ('train51.py','tree51.py','labels.json','remote_run.py','score51.py','rank51.py'):
        z.write(ROOT/f,'experiment/'+f)
    for f in ('reference.py','train.py'):
        d=ROOT.parent/'2026-11-22_widehead_macro95'
        z.write(d/f,d.name+'/'+f)
    d=ROOT.parent/'2026-11-21_final_recipe_cohorts'
    z.write(d/'protocol.json',d.name+'/protocol.json')
    assert all(n.endswith(('.py','.json')) for n in z.namelist())
digest=hashlib.sha256(zfile.read_bytes()).hexdigest()
state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
ContentsClient(session).upload(str(zfile),'/content/merged51_source_only.zip')
code=f"""
from pathlib import Path
import subprocess,sys,zipfile,hashlib
p=Path('/content/merged51_source_only.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}
dst=Path('/content/merged51')
with zipfile.ZipFile(p) as z:
    assert all(n.endswith(('.py','.json')) for n in z.namelist())
    z.extractall(dst)
work=dst/'experiment'
with (work/'progress.log').open('a') as log:
    job=subprocess.Popen([sys.executable,'-u','remote_run.py'],cwd=work,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('Started the 51-class job',job.pid)
"""
try:
    for msg in ColabRuntime(session.url,session.token).execute_code(code,timeout=90):
        print(re.sub(r'https?://\S+','[URL]',str(msg.get('text') or msg.get('evalue') or '')),flush=True)
        if msg.get('output_type')=='error':raise RuntimeError('Colab startup error')
except Exception as exc:raise SystemExit(type(exc).__name__) from None
