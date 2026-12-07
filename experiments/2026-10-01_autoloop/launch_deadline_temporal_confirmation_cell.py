from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
from google.colab import files
root=Path('/content/quic_autoloop_20261001');stage='deadline_temporal_mixture_seed_confirmation'
target=root/'code/run_deadline_temporal_confirmation.py'
assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()=='a2a97d266c001f301d73eee0d58b18b6625423ecbb4cef275ad974f2d16e35c9'
assert all(not (root/stage/f'seed{seed}').exists() for seed in [43,44]),'Inspect priorattempt before retry'
queue=root/(stage+'_queue.json');queue.write_text(json.dumps(dict(status='running',seeds=[43,44],completed=[])))
completed=[]
for seed in [43,44]:
 stem=f'{stage}_seed{seed}'
 with (root/(stem+'.log')).open('w') as log:
  process=subprocess.Popen([sys.executable,'-u',str(target),'--root',str(root),'--seed',str(seed)],cwd=root/'code',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  (root/(stem+'_process.json')).write_text(json.dumps(dict(pid=process.pid,seed=seed,status='running')))
  print('TEMPORAL_CONFIRM_STARTED',seed,process.pid,flush=True)
  for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
  result=process.wait();(root/(stem+'_process.json')).write_text(json.dumps(dict(pid=process.pid,seed=seed,status='stage_complete' if result==0 else 'failed',exit_code=result)))
  print('TEMPORAL_CONFIRM_EXIT',seed,result,flush=True);assert result==0
 report=root/stage/f'seed{seed}';summary=json.loads((report/'summary.json').read_text());assert summary['status']=='stage_complete' and len(summary['rows'])==8
 for name,expected in summary['artifacts'].items():assert hashlib.file_digest((report/name).open('rb'),'sha256').hexdigest()==expected
 run=Path(summary['run_dir']);paths=sorted([p for p in report.rglob('*') if p.is_file()]+[p for p in run.iterdir() if p.is_file()]+[target,root/(stem+'.log'),root/(stem+'_process.json'),root/f'deadline_temporal_mixture_seed{seed}_references.json',root/f'deadline_temporal_data/seed{seed}/data_manifest.json'])
 manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
 archive=root/(stem+'_complete.tar.gz')
 with tarfile.open(archive,'w:gz') as t:
  for p in paths:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
 receipt=dict(seed=seed,bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
 (root/(stem+'_backup_manifest.json')).write_text(json.dumps(receipt,indent=2))
 print(f'TEMPORAL_CONFIRM_BACKUP_{seed}_BEGIN');print(json.dumps(receipt));print(f'TEMPORAL_CONFIRM_BACKUP_{seed}_END',flush=True)
 files.download(str(archive));completed.append(seed)
 queue.write_text(json.dumps(dict(status='stage_complete' if len(completed)==2 else 'running',seeds=[43,44],completed=completed)))
print('TEMPORAL_CONFIRM_ALL_COMPLETE',completed,flush=True)
