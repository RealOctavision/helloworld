from pathlib import Path
import hashlib,json,tarfile
base=Path('/content/quic_autoloop_20261001');stage='deadline_staged_quic22';root=base/stage
summary=json.loads((root/'summary.json').read_text());assert summary['status']=='stage_complete'
process=json.loads((base/(stage+'_process.json')).read_text());assert process['exit_code']==0
rows=[]
for row in summary['rows']:
 group=row['groups']['all']
 rows.append(dict(label=row['label'],f1=group['metrics']['natural']['macro_f1'],fixed_named_far=group['breakdown']['named_unknown_apps']['accept_rate'],known_retention=group['operating']['known_coverage'],named_far90=next(x['named_false_accept'] for x in group['matched'] if x['target_known_retention']==.9),mean_wait_known_ms=row['mean_wait_known_ms']))
(root/'readout.json').write_text(json.dumps(dict(status='stage_complete',rows=rows,staged_details={k:v for k,v in summary['rows'][-1].items() if k!='groups'}),indent=2))
paths=sorted([p for p in root.rglob('*') if p.is_file()]+[base/'code'/name for name in ['run_deadline_staged_quic22.py','run_deadline_staged_exit.py','run_deadline_latency_budget.py','run_quic22_week47.py']]+[base/(stage+'.log'),base/(stage+'_process.json')])
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/(stage+'_complete.tar.gz')
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/(stage+'_backup_manifest.json')).write_text(json.dumps(receipt,indent=2))
print('QUIC22_STAGED_READOUT',json.dumps(rows))
print('QUIC22_STAGED_BACKUP_BEGIN');print(json.dumps(receipt));print('QUIC22_STAGED_BACKUP_END')
from google.colab import files
files.download(str(archive))
