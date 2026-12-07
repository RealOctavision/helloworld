"""Upload the public training/validation arrays to the one authorized session."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

ROOT=Path(__file__).resolve().parent
SRC=Path('/private/tmp/capstone-final-cohorts-1121')
state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
protocol=json.loads((ROOT.parent/'2026-11-21_widehead_final/protocol.json').read_text())

def upload(row):
    path=SRC/row['name']
    assert path.parent==SRC and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    for attempt in range(4):
        try:
            ContentsClient(session).upload(str(path),'/content/'+path.name)
            return path.name
        except Exception as e:
            if attempt==3:raise RuntimeError(f'Upload failed for {path.name}: {type(e).__name__}') from None
            time.sleep(2**attempt)

if __name__=='__main__':
    for split in ('train','calibration','base_valid'):
        pieces=[x for x in protocol['parts'] if x['split']==split]
        with ThreadPoolExecutor(5) as pool:
            for i,name in enumerate(pool.map(upload,pieces)):
                if i%10==0 or i+1==len(pieces):print(split,i+1,'/',len(pieces),flush=True)
