from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');root=base/'ucdavis19_probe'
assert json.loads((root/'summary.json').read_text())['status']=='stage_complete'
assert json.loads((base/'ucdavis19_probe_queue.json').read_text())['status']=='stage_complete'
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[base/'code/run_ucdavis19_probe.py',base/'ucdavis19_probe.log',base/'ucdavis19_probe_queue.json',base/'ucdavis19_public_weight_receipt.json',base/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'])
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'ucdavis19_linear_probe_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
    for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'ucdavis19_linear_probe_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('UCDAVIS_PROBE_BACKUP_BEGIN');print(json.dumps(receipt));print('UCDAVIS_PROBE_BACKUP_END')
from google.colab import files
files.download(str(archive))
