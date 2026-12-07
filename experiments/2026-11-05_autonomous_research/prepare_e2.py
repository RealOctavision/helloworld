"""Freeze first causal experiment before any new model is fitted."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, data): p.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')

manifest = json.loads((HERE/'inputs/manifest.json').read_text())
files = [HERE/'models.py', HERE/'train_campaign.py', HERE/'inputs/manifest.json']
files += sorted((HERE/'inputs').glob('e2_*.npz'))
hashes = {str(p.relative_to(HERE)): sha(p) for p in files}
common = dict(variant='ce', max_updates=3000, warmup_updates=150,
              eval_every=250, checkpoint_every=1000, batch_size=128,
              lr=.003, weight_decay=.0001, gamma=1., jitter=True,
              selection_metric='uniform_macro_f1')
jobs = [dict(common, id=f'e2_{period}_s{seed}', seed=seed,
             train_path=f'inputs/e2_{period}_s{seed}.npz',
             validation_path='inputs/e2_validation_march_late.npz')
        for seed in [401,402] for period in ['january','march','q1mix']]
protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
    question='At equal class-specific sample budget, does recency or month diversity explain temporal generalization?',
    classes=manifest['classes'], jobs=jobs,
    deadlines=dict(no_new_job_utc='2026-11-04T22:30:00Z',
                   training_stop_utc='2026-11-04T22:45:00Z',
                   recovery_deadline_utc='2026-11-04T23:00:00Z'),
    allowed_cuda_names=['T4','L4'], expected_sha256=hashes,
    comparison='Paired model initialization, class budgets, update count, permutation RNG, augmentation RNG, optimizer and validation block.',
    primary='Late-March uniform MacroF1; natural MacroF1/accuracy and all per-class scores also reported. April/May exploratory readout only after frozen selection.',
    extension_rule='A separate 10000-update-from-initialization experiment for ALL six conditions is eligible if at least one 3000-update selected-training uniform F1 < .90 and any condition has positive OLS validation-uniform-F1 slope over its last four checkpoints. No April/May metric determines extension. The 3000-update experiment remains independently reported.',
    limitations=manifest['limitations']+['Two seeds support only a screening conclusion; natural validation Hangouts support is 25.'])
for name in ['protocol_e2.json','protocol_e2_preflight.json']:
    if (HERE/name).exists(): raise FileExistsError(name)
write(HERE/'protocol_e2.json', protocol)
preflight = dict(protocol)
preflight['question'] = '100-update CUDA execution, throughput and artifact recovery preflight; excluded from research comparisons.'
preflight['jobs'] = [dict(jobs[0], id='cuda_preflight_100', max_updates=100,
                          warmup_updates=5, eval_every=50, checkpoint_every=100)]
write(HERE/'protocol_e2_preflight.json', preflight)
files += [HERE/'protocol_e2.json', HERE/'protocol_e2_preflight.json']
bundle = HERE/'e2_bundle.zip'
if bundle.exists(): raise FileExistsError(bundle)
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files: z.write(p, str(p.relative_to(HERE)))
write(HERE/'e2_bundle_manifest.json', dict(created_utc=protocol['created_utc'],
      bundle=bundle.name,bytes=bundle.stat().st_size,sha256=sha(bundle),
      files={str(p.relative_to(HERE)):sha(p) for p in files}))
print(json.dumps(dict(bundle=str(bundle),bytes=bundle.stat().st_size,sha256=sha(bundle))))
