from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');stage='deadline_latency_seed_confirmation';root=base/stage
for seed in [43,44]:assert json.loads((root/f'seed{seed}/summary.json').read_text())['status']=='stage_complete'
assert json.loads((base/(stage+'_queue.json')).read_text())['status']=='stage_complete'
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[base/'code/run_deadline_latency_budget.py',base/'code/run_deadline_latency_budget_v1.py',base/(stage+'.log'),base/(stage+'_queue.json'),base/'deadline_latency_seed_restore_manifest.json'])
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'deadline_latency_seed_confirmation_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'deadline_latency_seed_confirmation_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('DEADLINE_SEED_BACKUP_BEGIN');print(json.dumps(receipt));print('DEADLINE_SEED_BACKUP_END')
from google.colab import files
files.download(str(archive))
