from pathlib import Path
import json,hashlib,tarfile
root=Path('/content/quic_autoloop_20261001');report=root/'cross_period_quic22'
assert json.loads((report/'summary.json').read_text())['status']=='stage_complete'
paths=[p for p in report.rglob('*') if p.is_file() and 'raw' not in p.relative_to(report).parts and p.suffix in ['.json','.csv','.npz','.log','.md','.bin']]
paths += [root/'code/download_quic22_week47.py',root/'code/prepare_quic22_week47.py',root/'code/run_quic22_week47.py']
paths=sorted(set(paths));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=root/'quic22_week47_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
    for p in paths:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(root/'quic22_week47_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('QUIC22_BACKUP_MANIFEST_BEGIN')
print(json.dumps(receipt))
print('QUIC22_BACKUP_MANIFEST_END')

from google.colab import files
files.download(str(archive))
