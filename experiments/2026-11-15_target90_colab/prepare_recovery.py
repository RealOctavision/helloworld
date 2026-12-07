from pathlib import Path
import tarfile,json,hashlib,shutil,datetime
import numpy as np
r=Path(__file__).resolve().parent;ev=r/'interruption_incarnation1';ev.mkdir(exist_ok=True)
for p in r.glob('remote_*.log'):
 if not (ev/p.name).exists():shutil.copy2(p,ev/p.name)
assert set(np.unique(np.load(r/'data/split.npy')))=={1,2}
assert set(np.unique(np.load(r/'large/split.npy')))=={0}
files=list(r.glob('*.py'))+[r/'public_checkpoint.pth']+list(r.glob('*complete.json'))+[r/'fresh_first_done.json']
for folder in ['data','large','warmstart','runs','full_calibration','full_selection','stats_runs','stats_full','logit_maps','references']:
 files += [p for p in (r/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
archive=r/'recovery_bundle.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=2) as t:
 for p in sorted(set(files)):
  if p.exists():t.add(p,arcname=str(p.relative_to(r)))
v=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),parts=(archive.stat().st_size+16*1024*1024-1)//(16*1024*1024),files=len(set(files)),incarnation=2,tests_included=False,
 recovered_from='backup_extended.tar.gz + local prepared train/calibration/selection assets',prior_runtime_status='CLI usage confirmed0active assignments and0usage rate; new L4 allocated with same logical session name',observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(r/'recovery_manifest.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
