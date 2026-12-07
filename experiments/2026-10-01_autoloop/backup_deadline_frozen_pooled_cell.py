from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');stage='deadline_frozen_public_pooled';root=base/stage
assert json.loads((root/'summary.json').read_text())['status']=='stage_complete'
assert json.loads((base/(stage+'_queue.json')).read_text())['status']=='stage_complete'
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[base/'code/run_deadline_frozen_public.py',base/(stage+'.log'),base/(stage+'_queue.json'),base/'code/run_deadline_frozen_public_v2.py'])
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'deadline_frozen_public_pooled_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'deadline_frozen_public_pooled_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('FROZEN_POOLED_BACKUP_BEGIN');print(json.dumps(receipt));print('FROZEN_POOLED_BACKUP_END')
from google.colab import files
files.download(str(archive))
