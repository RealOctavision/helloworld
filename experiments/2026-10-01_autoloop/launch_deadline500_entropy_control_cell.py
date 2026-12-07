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

# Frozen comparator evaluation follows only after both training processes exit cleanly.
import subprocess,sys,base64,gzip
source=gzip.decompress(base64.b64decode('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'))
assert hashlib.sha256(source).hexdigest()=='a45c11aaa4bdcfa6e4963705195d4fa0fcc7d6e1a1a7d430d760b797f4169a04'
target=base/'code/run_deadline500_entropy_control.py'
if target.exists():assert target.read_bytes()==source
else:target.write_bytes(source)
assert not (base/'deadline500_entropy_control').exists(),'Inspect any existing attempt before restarting'
with (base/'deadline500_entropy_control.log').open('w') as log:
 process=subprocess.Popen([sys.executable,'-u',str(target),'--root',str(base)],cwd=base/'code',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (base/'deadline500_entropy_control_process.json').write_text(json.dumps(dict(pid=process.pid,status='running')))
 print('ENTROPY500_CONTROL_STARTED',process.pid,flush=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 result=process.wait()
 (base/'deadline500_entropy_control_process.json').write_text(json.dumps(dict(pid=process.pid,status='stage_complete' if result==0 else 'failed',exit_code=result)))
 print('ENTROPY500_CONTROL_EXIT',result,flush=True)
 assert result==0
root=base/'deadline500_entropy_control';study=read(root/'summary.json');assert study['status']=='stage_complete' and len(study['seeds'])==3
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[target,base/'deadline500_entropy_control.log',base/'deadline500_entropy_control_process.json'])
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'deadline500_entropy_control_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'deadline500_entropy_control_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('ENTROPY500_CONTROL_BACKUP_BEGIN');print(json.dumps(receipt));print('ENTROPY500_CONTROL_BACKUP_END')
files.download(str(archive))
