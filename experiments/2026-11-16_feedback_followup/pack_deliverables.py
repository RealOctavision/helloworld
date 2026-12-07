"""Recover results and model checkpoints without multi-GB transient logit caches."""
from pathlib import Path
import tarfile,hashlib,json,sys,platform,importlib.metadata,time
H=Path('/content/review53');O=H/'followup';dest=H/'recovery';dest.mkdir(exist_ok=True)
for log,marker in [('campaign.log','FOLLOWUP_CAMPAIGN_DONE'),('data_budget.log','DATA_BUDGET_DONE'),('parallel_temporal.log','PARALLEL_TEMPORAL_DONE')]:
 assert marker in (H/log).read_text(),f'Not finished: {log}'
for pattern,expected in [('paired_*/result.json',9),('tree_*/result.json',3),('temporal/*/result.json',4),('temporal/*/em.json',4),('data_budget/*/result_*.json',4)]:
 assert len(list(O.glob(pattern)))==expected,(pattern,expected)
for p in O.glob('temporal/*/em.json'):assert json.loads(p.read_text())['final_posterior_recomputed']
env=dict(python=sys.version,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['torch','numpy','xgboost','scikit-learn','scipy','cesnet-models','tables']})
import torch
env.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,code_sha256={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in H.glob('*.py')})
(O/'environment.json').write_text(json.dumps(env,indent=2))
exclude={'calibration_neural.npy','calibration_tree.npy','confirmation_neural.npy','confirmation_tree.npy','calibration_logits.npy','test_logits.npy'}
files=[p for p in O.rglob('*') if p.is_file() and p.name not in exclude]
extra=[p for p in H.glob('*.py')]+[p for p in H.glob('*.log')]
extra += [p for p in (H/'temporal').rglob('manifest.json')]+[H/'temporal/ready.json',H/'data/ready.json',H/'data/train/manifest.json']
for base in [H/'temporal',H/'data']:
 for split in ['train','calibration','selection','confirmation','test']:
  extra += [base/split/f'{name}.npy' for name in ['id','y','month','day','gh','novel_mask'] if (base/split/f'{name}.npy').exists()]
extra += list((H/'data/train').glob('cap*.npy'))
archive=dest/'followup_complete.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=3) as t:
 for p in files:t.add(p,arcname='results/'+str(p.relative_to(O)))
 for p in extra:
  if p.exists():t.add(p,arcname='source_and_provenance/'+str(p.relative_to(H)))
 for name in ['run_campaign.py','data_budget.py','recover_analysis.py','diagnose_parity.py','matched_cnn.py','refine_pr_plot.py','rerun_em.py','start_parallel_budget.py','parallel_temporal.py']:
  p=H.parent/name
  if p.exists():t.add(p,arcname='source_and_provenance/launchers/'+name)
spec=dict(bytes=archive.stat().st_size,sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),parts=[])
with archive.open('rb') as f:
 i=0
 while b:=f.read(12*1024*1024):
  p=dest/f'followup.part{i:03d}';p.write_bytes(b);spec['parts'].append(dict(name=p.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()));i+=1
(dest/'manifest.json').write_text(json.dumps(spec,indent=2));print('RECOVERY_READY',spec['bytes'],len(spec['parts']),spec['sha256'],flush=True)
