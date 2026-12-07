from pathlib import Path
import hashlib,json,tarfile,csv,statistics
base=Path('/content/quic_autoloop_20261001');READ=lambda p:json.loads(p.read_text())
seedroot=base/'deadline_staged_quic22_seed_confirmation';frozenroot=base/'deadline_frozen_quic22'
assert READ(base/'deadline_staged_quic22_seed_confirmation_queue.json')['status']=='stage_complete'
assert READ(base/'deadline_frozen_quic22_process.json')['exit_code']==0

def compact(row):
 g=row['groups']['all']
 return dict(f1=g['metrics']['natural']['macro_f1'],fixed_named_far=g['breakdown']['named_unknown_apps']['accept_rate'],known_retention=g['operating']['known_coverage'],named_far90=next(x['named_false_accept'] for x in g['matched'] if x['target_known_retention']==.9))
seedrows=[];details=[]
for seed in [42,43,44]:
 path=base/'deadline_staged_quic22' if seed==42 else seedroot/f'seed{seed}'
 study=READ(path/'summary.json');assert study['status']=='stage_complete'
 for row in study['rows']:
  seedrows.append(dict(seed=seed,label=row['label'],**compact(row),mean_wait_known_ms=row['mean_wait_known_ms']))
 details.append(dict(seed=seed,**{k:v for k,v in study['rows'][-1].items() if k!='groups'}))
aggregates=[]
for label in ['250','500','1000','staged']:
 rows=[r for r in seedrows if r['label']==label]
 aggregates.append(dict(label=label,**{k:statistics.mean(r[k] for r in rows) for k in ['f1','fixed_named_far','known_retention','named_far90','mean_wait_known_ms']},f1_seed_sd=statistics.stdev(r['f1'] for r in rows)))
(seedroot/'readout.json').write_text(json.dumps(dict(status='stage_complete',rows=seedrows,means=aggregates,staged_details=details,caution='Equal seed averages on one existing cohort; seed SD is not an independent-test confidence interval. Waiting excludes capture/queue/inference.'),indent=2))
with (seedroot/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(seedrows[0]));w.writeheader();w.writerows(seedrows)
study=READ(frozenroot/'summary.json');assert study['status']=='stage_complete'
frozenrows=[]
for row in study['rows']:
 prior=READ(base/row['label']/'summary.json')
 frozenrows.append(dict(label=row['label'],**compact(row),monthly_2025_f1=statistics.mean(compact(x)['f1'] for x in prior['rows']),monthly_2025_named_far90=statistics.mean(compact(x)['named_far90'] for x in prior['rows'])))
anchor=study['teacher_baseline'];current=dict(groups=anchor['groups']['msp'])
teacher=READ(base/'deadline_latency_budget/summary.json');monthly=[x for x in teacher['rows'] if x['deadline_ms']==1000]
frozenrows.append(dict(label='current_teacher',**compact(current),monthly_2025_f1=statistics.mean(compact(x)['f1'] for x in monthly),monthly_2025_named_far90=statistics.mean(compact(x)['named_far90'] for x in monthly)))
(frozenroot/'readout.json').write_text(json.dumps(dict(status='stage_complete',rows=frozenrows),indent=2))
with (frozenroot/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(frozenrows[0]));w.writeheader();w.writerows(frozenrows)
paths=[p for folder in [seedroot,frozenroot] for p in folder.rglob('*') if p.is_file()]
paths += [base/'code'/n for n in ['run_deadline_staged_quic22.py','run_deadline_staged_quic22_v1.py','run_deadline_staged_exit.py','run_deadline_latency_budget.py','run_deadline_frozen_quic22.py','run_quic22_week47.py']]
paths += [base/n for n in ['deadline_staged_quic22_seed_confirmation.log','deadline_staged_quic22_seed_confirmation_queue.json','deadline_frozen_quic22.log','deadline_frozen_quic22_process.json','deadline_frozen_quic22_plan.json']]
paths=sorted(paths);assert len(paths)==len(set(paths))
manifest={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in paths}
archive=base/'quic22_deadline_and_frozen_followup_complete.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in paths:t.add(p,arcname=str(p.relative_to(base)),recursive=False)
receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),files=manifest)
(base/'quic22_deadline_and_frozen_followup_backup_manifest.json').write_text(json.dumps(receipt,indent=2))
print('QUIC22_SEED_READOUT',json.dumps(aggregates));print('QUIC22_FROZEN_READOUT',json.dumps(frozenrows))
print('QUIC22_FOLLOWUP_BACKUP_BEGIN');print(json.dumps(receipt));print('QUIC22_FOLLOWUP_BACKUP_END')
from google.colab import files
files.download(str(archive))
