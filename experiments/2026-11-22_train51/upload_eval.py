"""Send only public numerical benchmark packs and split offsets to the allocated runtime."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

root=Path(__file__).resolve().parent
p=json.loads((root.parent/'2026-11-21_widehead_final/protocol.json').read_text())
preserved=Path('/private/tmp/capstone-final-cohorts-1121')
extras=Path('/private/tmp/capstone_merged51_eval')
state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
files=[]
for part in p['parts']:
    if part['split'] in ('selection','test'):
        path=preserved/part['name']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==part['sha256']
        files.append(path)
files.extend(sorted(extras.glob('extra51_*.npz')))
files.append(extras/'extra51_splits.zip')
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
def push(path):
    for attempt in range(4):
        try:
            ContentsClient(session).upload(str(path),'/content/'+path.name)
            return
        except Exception as e:
            if attempt==3:raise RuntimeError(path.name+': '+type(e).__name__) from None
            time.sleep(2**attempt)
with ThreadPoolExecutor(5) as pool:
    for i,_ in enumerate(pool.map(push,files)):
        if i%15==0:print('Public packs',i+1,'/',len(files),flush=True)
file=extras/'extra51_ready.json'
file.write_text(json.dumps(manifest))
push(file)
print('Evaluation inputs ready',len(files),flush=True)
