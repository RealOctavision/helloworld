from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,time,requests
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
H=Path(__file__).resolve().parent;P=H/'upload_parts';P.mkdir(exist_ok=True)
c=ContentsClient(state.get_session('capstone-revision-20261118'))
original_request=requests.request
def request(*args,**kw):kw.setdefault('timeout',(15,120));return original_request(*args,**kw)
requests.request=request
parts=[]
with (H/'frozen_minimal.tar.gz').open('rb') as f:
    i=0
    while data:=f.read(8*1024*1024):
        p=P/f'frozen_part_{i:03d}';p.write_bytes(data);parts.append(p);i+=1
def upload(p):
    for attempt in range(3):
        try:c.upload(str(p),'/content/'+p.name);print('UPLOADED',p.name,p.stat().st_size,flush=True);return
        except requests.RequestException:
            if attempt==2:raise RuntimeError('Upload failed: '+p.name) from None
            time.sleep(3)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(upload,parts))
for name in ['evaluate_fresh.py','decision_rules.py','fresh_policy_freeze.json']:c.upload(str(H/name),'/content/revision53/'+name)
manifest=dict(parts=[p.name for p in parts],sha256=hashlib.file_digest((H/'frozen_minimal.tar.gz').open('rb'),'sha256').hexdigest())
(P/'frozen_parts.json').write_text(json.dumps(manifest));c.upload(str(P/'frozen_parts.json'),'/content/frozen_parts.json')
print('FROZEN_UPLOAD_COMPLETE',manifest['sha256'],flush=True)
