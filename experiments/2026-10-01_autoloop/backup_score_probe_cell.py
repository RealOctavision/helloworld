from pathlib import Path
import json,hashlib,tarfile
root=Path('/content/quic_autoloop_20261001');report=root/'deadline_score_probe'
assert json.loads((report/'summary.json').read_text())['status']=='stage_complete'
paths=[p for p in report.rglob('*') if p.is_file() and (p.suffix in ['.json','.csv'] or p.name in ['best.pt','validation_predictions.npz'] or p.name.endswith('_scores.npz'))]
paths += [root/'score_probe_references.json',root/'code/run_deadline_score_probe.py',root/'trainable_runtime_environment.json']
paths=sorted(set(paths));manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=root/'score_probe_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
    for p in paths:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(root/'score_probe_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('SCORE_PROBE_BACKUP_MANIFEST_BEGIN')
print(json.dumps(receipt))
print('SCORE_PROBE_BACKUP_MANIFEST_END')

from google.colab import files
files.download(str(archive))
