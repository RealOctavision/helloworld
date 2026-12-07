"""Package only sealed validation data and existing experts; no retraining/test."""
from pathlib import Path
import tarfile,json,hashlib
r=Path(__file__).resolve().parent
files=list(r.glob('*.py'))+[r/'public_checkpoint.pth',r/'large/manifest.json']
files += [p for p in (r/'data').iterdir() if p.is_file()]
for arm in ['no_ipt','with_ipt']:
    base=f'fresh_mlp_100000_{arm}_s815'
    for folder in [f'runs/{base}',f'runs/blend_{base}_stats25',f'full_selection/{base}',f'full_selection/blend_{base}_stats25',f'full_calibration/{base}',f'stats_runs/{arm}']:
        files += [p for p in (r/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='logits.npy']
archive=r/'calibration_recovery_bundle.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=2) as t:
    for p in sorted(set(files)):t.add(p,arcname=str(p.relative_to(r)))
v=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),parts=(archive.stat().st_size+16777215)//16777216,incarnation=3,training_included=False,test_included=False)
(r/'calibration_recovery_manifest.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
