"""Describe saved prediction flips; no inference, fitting or threshold search."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import statistics

HERE = Path(__file__).resolve().parent
readout_path = HERE/'readout.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
source_sha = sha(readout_path)
data = json.loads(readout_path.read_text())
native_classes = {'youtube','instagram','snapchat','spotify'}
results = {}

for seed, run in data['seeds'].items():
    gate = run['operating_point']['accept_threshold']
    cohorts = {}
    for name, cohort in run['cohorts'].items():
        rows = [r for r in cohort['rows'] if r['split']=='development' or name not in ['native','new_native']]
        contrasts = {}
        for before, after in [('B','C'),('C','D'),('B','D')]:
            events = {k:[] for k in ['correct_accept_gains','correct_accept_losses','new_unknown_accepts','removed_unknown_accepts']}
            for row in rows:
                a,b = row['models'][before],row['models'][after]
                ac = row['y']>=0 and a['prediction_index']==row['y']
                bc = row['y']>=0 and b['prediction_index']==row['y']
                detail = dict(id=row['id'],service=row['service'],role=row['role'],y=row['y'],
                    native_training_class=row['service'] in native_classes,
                    before=a,after=b,before_gate_margin=a['entropy_score']-gate,
                    after_gate_margin=b['entropy_score']-gate,same_argmax=a['argmax_index']==b['argmax_index'])
                if ac and not bc:
                    detail['loss_type'] = 'still_argmax_correct_but_rejected' if b['argmax_index']==row['y'] else 'argmax_became_wrong'
                    events['correct_accept_losses'].append(detail)
                if bc and not ac: events['correct_accept_gains'].append(detail)
                if row['y']<0 and b['accepted'] and not a['accepted']: events['new_unknown_accepts'].append(detail)
                if row['y']<0 and a['accepted'] and not b['accepted']: events['removed_unknown_accepts'].append(detail)
            slices = {}
            for label, selected in [('known_native_classes',[r for r in rows if r['y']>=0 and r['service'] in native_classes]),
                                    ('known_other_classes',[r for r in rows if r['y']>=0 and r['service'] not in native_classes]),
                                    ('unknown',[r for r in rows if r['y']<0])]:
                differences = [r['models'][after]['entropy_score']-r['models'][before]['entropy_score'] for r in selected]
                slices[label] = dict(n=len(selected),mean_confidence_change=statistics.mean(differences) if differences else None,
                    median_confidence_change=statistics.median(differences) if differences else None,
                    correct_accept_delta=sum(r['y']>=0 and r['models'][after]['prediction_index']==r['y'] for r in selected)-sum(r['y']>=0 and r['models'][before]['prediction_index']==r['y'] for r in selected),
                    argmax_correct_delta=sum(r['y']>=0 and r['models'][after]['argmax_index']==r['y'] for r in selected)-sum(r['y']>=0 and r['models'][before]['argmax_index']==r['y'] for r in selected))
            contrasts[before+'_to_'+after] = dict(events=events,counts={k:len(v) for k,v in events.items()},
                loss_types=dict(Counter(x['loss_type'] for x in events['correct_accept_losses'])),
                loss_classes=dict(Counter(x['service'] for x in events['correct_accept_losses'])),
                new_unknown_same_argmax=sum(x['same_argmax'] for x in events['new_unknown_accepts']),
                new_unknown_predicted_classes=dict(Counter(x['after']['argmax'] for x in events['new_unknown_accepts'])),
                new_unknown_predicted_native_training_classes=sum(x['after']['argmax'] in native_classes for x in events['new_unknown_accepts']),
                slices=slices)
        cohorts[name]=contrasts
    results[seed]=cohorts

assert sha(readout_path)==source_sha
out = dict(status='saved_output_diagnosis_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
    readout_sha256=source_sha,script_sha256=sha(Path(__file__)),new_training=0,new_inference=0,new_calibration=0,
    thresholds_searched_or_changed=False,seeds=results,
    interpretation_scope='Describes already observed development flips. No causal attribution to a layer or proof of final generalization.')
(HERE/'saved_output_diagnosis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
for seed,cohorts in results.items():
    for name in ['202505','QUIC22_Week47']:
        for contrast in ['B_to_C','C_to_D','B_to_D']:
            item=cohorts[name][contrast]
            print(json.dumps(dict(seed=seed,cohort=name,contrast=contrast,
                counts=item['counts'],loss_types=item['loss_types'],loss_classes=item['loss_classes'],
                new_unknown_same_argmax=item['new_unknown_same_argmax'],new_unknown_predicted_classes=item['new_unknown_predicted_classes'],
                new_unknown_predicted_native_training_classes=item['new_unknown_predicted_native_training_classes']),ensure_ascii=False))
