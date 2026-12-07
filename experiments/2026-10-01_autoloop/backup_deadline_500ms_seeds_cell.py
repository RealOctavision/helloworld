from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');stage='deadline_teacher_500ms_seed_confirmation';root=base/stage
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
queue=read(base/(stage+'_queue.json'))
assert queue['status']=='stage_complete' and [r['seed'] for r in queue['completed']]==[43,44] and all(r['exit_code']==0 for r in queue['completed'])
paths=[p for p in root.rglob('*') if p.is_file()]
for seed in [43,44]:
 summary=read(root/f'seed{seed}/summary.json');assert summary['status']=='stage_complete' and len(summary['rows'])==4
 run=Path(summary['run_dir']);assert sha(run/'best.pt')==summary['record']['checkpoint_sha256'] and summary['record']['epochs_run']==20
 assert sha(root/f'seed{seed}/validation_predictions.npz')==summary['validation_predictions_sha256']
 for row in summary['rows']:assert sha(root/f"seed{seed}/{row['cohort']}_predictions.npz")==row['predictions_sha256']
 paths += [p for p in run.iterdir() if p.is_file()]
paths += [base/'code'/n for n in ['run_deadline_500ms_adaptation.py','run_deadline_500ms_adaptation_v1.py','run_teacher_outlier_exposure.py','run_deadline_latency_budget.py']]
paths += [base/(stage+'.log'),base/(stage+'_queue.json'),base/'deadline_teacher500_seed_restore_manifest.json']
paths=sorted(paths);assert len(paths)==len(set(paths))
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
archive=base/(stage+'_complete.tar.gz')
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=sha(archive),files=manifest)
(base/(stage+'_backup_manifest.json')).write_text(json.dumps(receipt,indent=2))
print('TEACHER500_SEEDS_BACKUP_BEGIN');print(json.dumps(receipt));print('TEACHER500_SEEDS_BACKUP_END')
from google.colab import files
files.download(str(archive))
