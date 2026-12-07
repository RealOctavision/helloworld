"""Describe cached B targets and D-to-E prediction flips without new inference."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE))
import evaluate_consistency as e

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
plan,readout = read(HERE/'plan.json'),read(HERE/'readout.json')
protocol = read(ROOT/plan['paths']['protocol'])
classes = protocol['class_order']
sources = {str(p.relative_to(ROOT)):sha(p) for p in [HERE/'plan.json',HERE/'readout.json',Path(__file__)]}
results = {}
for seed,run in readout['seeds'].items():
    folder = HERE/'runs'/f'seed{seed}'
    target_path = folder/'source_targets.npz'
    metric = read(folder/'metrics.json')
    assert sha(target_path)==metric['identity']['source_targets_sha256']
    sources[str(target_path.relative_to(ROOT))] = sha(target_path)
    with np.load(target_path,allow_pickle=False) as f:
        targets = f['logits'];indices = {name:f[name] for name in ['source_known_indices','source_outside_indices']}
    assert targets.shape==(100,96,20)
    targets = torch.from_numpy(targets)
    policy = run['operating_point'];populations = {}
    for name,sl,key in [('known',slice(0,48),'source_known_indices'),('outside',slice(48,96),'source_outside_indices')]:
        logits = targets[:,sl].reshape(-1,20)
        probs = torch.softmax(logits.double()/2.,dim=1)
        nonuniformity = (probs*(torch.log(probs)+np.log(20.))).sum(1).numpy()
        confidence = np.asarray(e.prior.ranking_scores(logits,policy['temperature'])['entropy'])
        populations[name] = dict(draws=4800,unique_source_indices=int(np.unique(indices[key]).size),
            mean_KL_target_to_uniform_at_T2=float(nonuniformity.mean()),
            median_KL_target_to_uniform_at_T2=float(np.median(nonuniformity)),
            B_original_gate_accepts=int((confidence>=policy['accept_threshold']).sum()),
            B_original_gate_accept_fraction=float((confidence>=policy['accept_threshold']).mean()),
            B_argmax_classes=dict(Counter(classes[i] for i in logits.argmax(1).tolist())),
            target_rows_are_training_draws_not_independent_evaluation=True)
    flips = {}
    for name,cohort in run['cohorts'].items():
        rows = [x for x in cohort['rows'] if x['split']=='development' or name not in ['native','new_native']]
        changes = {k:[] for k in ['new_unknown_accepts','removed_unknown_accepts','gained_correct_accepts','lost_correct_accepts']}
        for row in rows:
            a,b = row['models']['D'],row['models']['E']
            detail = dict(id=row['id'],service=row['service'],role=row['role'],y=row['y'],before=a,after=b,
                before_margin=a['entropy_score']-policy['accept_threshold'],after_margin=b['entropy_score']-policy['accept_threshold'],
                same_argmax=a['argmax_index']==b['argmax_index'])
            if row['y']<0:
                if b['accepted'] and not a['accepted']:changes['new_unknown_accepts'].append(detail)
                if a['accepted'] and not b['accepted']:changes['removed_unknown_accepts'].append(detail)
            else:
                ac,bc = a['prediction_index']==row['y'],b['prediction_index']==row['y']
                if bc and not ac:changes['gained_correct_accepts'].append(detail)
                if ac and not bc:changes['lost_correct_accepts'].append(detail)
        flips[name] = dict(counts={k:len(v) for k,v in changes.items()},events=changes,
            gained_known_classes=dict(Counter(x['service'] for x in changes['gained_correct_accepts'])),
            lost_known_classes=dict(Counter(x['service'] for x in changes['lost_correct_accepts'])),
            new_unknown_predicted_classes=dict(Counter(x['after']['argmax'] for x in changes['new_unknown_accepts'])),
            new_unknown_same_argmax=sum(x['same_argmax'] for x in changes['new_unknown_accepts']))
    results[seed] = dict(target_populations=populations,flips=flips)
    print(json.dumps(dict(seed=seed,outside_targets=populations['outside'],
        reference_flips={name:{k:v for k,v in flips[name].items() if k!='events'} for name in ['202505','QUIC22_Week47']}),ensure_ascii=False))
for rel,digest in sources.items():assert sha(ROOT/rel)==digest
result = dict(status='cached_target_and_flip_diagnosis_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
    new_training=0,new_neural_inference=0,new_calibration=0,new_threshold_search=0,sources_sha256=sources,seeds=results,
    limits=['Cachedtargets are source training draws, not independentheldoutFAR.','NonuniformBtargets anduniformOE have differenttargets, butthisdoesnotprovewhichlosscomponentcausedreferenceunknownchanges.','A population ablation must keep knownanchorweight .5 unchanged: E=.5knownKL+.5outsideKL; removingoutside mustnotdoubleknownanchorweight.'])
(HERE/'target_and_flip_diagnosis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
