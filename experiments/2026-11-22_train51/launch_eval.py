"""Start evaluation on the same allocated runtime without transferring parameters."""
from pathlib import Path
import os
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime

root=Path(__file__).resolve().parent
state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
client=ContentsClient(session)
for filename in ('score51.py','rank51.py','eval_colab.py'):
    client.upload(str(root/filename),'/content/merged51/experiment/'+filename)
code="""from pathlib import Path
import subprocess,sys
p=Path('/content/merged51/experiment')
with (p/'evaluation.log').open('a') as log:
    job=subprocess.Popen([sys.executable,'-u','eval_colab.py'],cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('Launched evaluation',job.pid)
"""
rc=0
try:
    for msg in ColabRuntime(session.url,session.token).execute_code(code,timeout=90):
        if msg.get('output_type')=='error':rc=1
        if msg.get('text','').startswith('Launched evaluation'):print(msg['text'],flush=True)
except Exception as exc:
    print(type(exc).__name__,flush=True);rc=1
os._exit(rc)
