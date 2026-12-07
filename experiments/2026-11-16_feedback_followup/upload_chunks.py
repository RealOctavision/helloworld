from pathlib import Path
import hashlib,json,time
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent
state.auth_provider=AuthProvider.OAUTH2
c=ContentsClient(state.get_session('capstone-feedback-20261116'))
src=H/'support_bundle.tar.gz';parts=[]
with src.open('rb') as f:
    i=0
    while block:=f.read(12*1024**2):
        name=f'support.part{i:03d}';p=H/name;p.write_bytes(block)
        for attempt in range(4):
            try:c.upload(str(p),'/content/'+name);break
            except Exception as e:
                print('RETRY',name,type(e).__name__,flush=True)
                if attempt==3:raise
                time.sleep(2)
        parts.append(dict(name=name,sha256=hashlib.sha256(block).hexdigest()))
        print('UPLOADED',name,flush=True);i+=1
manifest=dict(parts=parts,sha256=hashlib.file_digest(src.open('rb'),'sha256').hexdigest())
p=H/'support_parts.json';p.write_text(json.dumps(manifest));c.upload(str(p),'/content/support_parts.json')
print('UPLOAD_COMPLETE',len(parts),flush=True)
