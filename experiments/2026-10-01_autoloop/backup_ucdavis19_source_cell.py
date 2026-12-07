from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');root=base/'ucdavis19'
assert json.loads((root/'audit_queue.json').read_text())['status']=='stage_complete'
assert (root/'time_diagnostic.json').exists()
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[base/'code/audit_ucdavis19.py',base/'code/audit_ucdavis19_initial.py'])
assert not any(p.suffix=='.partial' for p in paths)
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'ucdavis19_source_audit.tar'
with tarfile.open(archive,'w') as t:
    for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'ucdavis19_source_audit_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('UCDAVIS_SOURCE_BACKUP_BEGIN');print(json.dumps(receipt));print('UCDAVIS_SOURCE_BACKUP_END')
from google.colab import files
files.download(str(archive))
