from pathlib import Path
import json,tarfile,hashlib
r=Path('/content/target90');assert not r.exists()
a=Path('/content/frozen_assets.tar.gz')
assert a.stat().st_size==129007843 and hashlib.file_digest(a.open('rb'),'sha256').hexdigest()=='9844270f885786bad00c7253d1da91e0fdb7fef66f03e9320beac4d0f497b5d5'
r.mkdir()
with tarfile.open(a) as t:t.extractall(r,filter='data')
f=r/'frozen_final.json';assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==(r/'frozen_final.sha256').read_text().strip()
print('FROZEN_ASSETS_RESTORED',len(json.loads(f.read_text())['candidates']))
