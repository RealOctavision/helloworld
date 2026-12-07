"""Check new native OE/development partitioning without model inference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-03_input_contract'))
import replay as r

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
sources = [Path(__file__), HERE/'design.json', HERE/'development/plan.json',
           Path(r.__file__), Path(r.runner.__file__), Path(r.runner.legacy.__file__)]
groups = {}
for name, folder in [('old_native', HERE.parent/'2026-10-03_domain_adaptation/admitted_data'),
                     ('new_native', HERE/'development')]:
    manifest_path, input_path = folder/'input_manifest.json', folder/'inputs.npz'
    d = read(manifest_path)
    assert d['status'] == 'complete' and sha(input_path) == d['inputs_sha256']
    with np.load(input_path, allow_pickle=False) as f:
        x, y = f['X'], f['y']
    assert x.shape == (len(d['rows']), 3, 30) and x.dtype == np.int32
    assert np.array_equal(y, [row['y'] for row in d['rows']])
    groups[name] = dict(manifest=d, X=x, y=y)
    sources += [manifest_path, input_path]
old, new = groups['old_native'], groups['new_native']
assert old['manifest']['class_order'] == new['manifest']['class_order']
plan = read(HERE/'development/plan.json')
assert new['manifest']['plan_sha256'] == sha(HERE/'development/plan.json')
assert new['manifest']['all_registered_sessions_captured']
assert not new['manifest']['inference_performed']
assert new['manifest']['capture_status'] == 'capture_complete'
admitted_sessions = {row['capture_id'] for row in new['manifest']['rows']}
missing_sessions = [row['id'] for row in plan['sessions'] if row['id'] not in admitted_sessions]
all_rows = []
for name, g in groups.items():
    normalized = r.runner.clip(g['X'])
    for i, row in enumerate(g['manifest']['rows']):
        all_rows.append(dict(row, cohort=name, row_index=i,
            raw_sha256=hashlib.sha256(np.ascontiguousarray(g['X'][i],dtype='<i4').tobytes()).hexdigest(),
            normalized_sha256=hashlib.sha256(np.ascontiguousarray(normalized[i],dtype='<f4').tobytes()).hexdigest()))
assert len({row['id'] for row in all_rows}) == len(all_rows)
train = [row for row in all_rows if row['split']=='train']
dev = [row for row in all_rows if row['split']=='development']
assert len(train)+len(dev) == len(all_rows)
assert sum(row['cohort']=='old_native' for row in train) == 18
assert all(row['y']>=0 for row in train if row['cohort']=='old_native')
new_train = [row for row in train if row['cohort']=='new_native']
assert all(row['y']==-1 for row in new_train)
training_sessions = Counter(row['service'] for row in plan['sessions'] if row['split']=='train')
assert training_sessions == Counter(discord=4, cloudflare=4, python=4)
assert all(row['split']=='development' for row in all_rows if row['service']=='bing')
collisions = dict(session=sorted({x['capture_id'] for x in train} & {x['capture_id'] for x in dev}), raw=[], normalized=[])
contradictions, uniqueness = {}, {}
for field, label in [('raw_sha256','raw'), ('normalized_sha256','normalized')]:
    lookup = defaultdict(list)
    for row in train:
        lookup[row[field]].append(row)
    for row in dev:
        if row[field] in lookup:
            collisions[label].append(dict(development=row['id'], training=[x['id'] for x in lookup[row[field]]]))
    contradictions[label] = [dict(ids=[r['id'] for r in rows],labels=[r['y'] for r in rows])
        for rows in lookup.values() if len({r['y'] for r in rows})>1]
    uniqueness[label] = dict(training_rows=len(train), unique_training_inputs=len(lookup),
        unique_new_outside_training_inputs=len({row[field] for row in new_train}),
        development_rows=len(dev), unique_development_inputs=len({row[field] for row in dev}))
ready = not missing_sessions and not any(collisions.values()) and not any(contradictions.values()) and len(new_train)==12
result = dict(status='ready_for_execution_registration' if ready else 'admission_needs_resolution',
    completed_utc=datetime.now(timezone.utc).isoformat(),new_inference=0,new_training=0,
    model_scores_read_for_admission=False,missing_registered_sessions=missing_sessions,
    combined_counts=dict(rows=len(all_rows),training_known=18,training_outside=len(new_train),
        development_known=sum(x['y']>=0 for x in dev),development_outside=sum(x['y']<0 for x in dev)),
    cohort_counts={name:dict(rows=len(g['X']),by_split=dict(Counter(x['split'] for x in g['manifest']['rows'])),
        by_split_service=dict(Counter(x['split']+'/'+x['service'] for x in g['manifest']['rows']))) for name,g in groups.items()},
    train_development_collisions=collisions,contradictory_training_inputs=contradictions,uniqueness=uniqueness,
    rows=all_rows,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
    limitations=['Fresh development on the same physical host/network, not a final test.',
        'Bing is excluded from this native OE training only; historical pretraining/OE exposure is not established.',
        'Unknown document-only and known fullpage/video workloads differ.',
        'This overlap check concerns native partitions; public source training/calibration contain repeated PPI features.',
        'Preflight data are excluded; failed admission remains visible in the original manifests.'])
(HERE/'data_readiness.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['rows','source_sha256']},ensure_ascii=False,indent=2))
assert ready, 'Preserved admission shortfall/collision requires diagnosis before training'
