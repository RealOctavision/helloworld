"""Summarize fixed MSP/entropy transfer and accepted-known accuracy tradeoffs."""
import hashlib
import json
from pathlib import Path
import statistics
from read_score_probe import metrics


def main(root):
    source=root/'deadline_entropy_transfer/summary.json';study=json.loads(source.read_text())
    assert study['status']=='stage_complete' and len(study['rows'])==20
    rows=[]
    for condition in study['rows']:
        assert condition['msp_arrays_exact'] and condition['class_metrics_unchanged']
        assert set(condition['groups'])=={'msp','entropy'}
        for score,groups in condition['groups'].items():
            for group in ['all','without_prior_exact_development_inputs' if condition['month']=='202410' else 'without_original_exact_negative_training_inputs']:
                original=metrics(condition['groups']['msp'][group]);value=metrics(groups[group])
                assert original['f1']==value['f1']
                rows.append(dict(label=condition['label'],month=condition['month'],variant=condition['variant'],score=score,
                    group=group,metrics=value,delta_msp_pp={k:100*(value[k]-original[k]) for k in value},matched=groups[group]['matched']))
    assert len(rows)==80
    means=[]
    for label in ['clean_trainable','joint_trainable']:
        for variant in ['baseline','size0.95','size1.05']:
            for score in ['msp','entropy']:
                for group in ['all','without_original_exact_negative_training_inputs']:
                    selected=[r for r in rows if (r['label'],r['variant'],r['score'],r['group'])==(label,variant,score,group) and r['month']!='202410']
                    assert len(selected)==3
                    means.append(dict(label=label,variant=variant,score=score,group=group,
                        **{name:{k:statistics.mean(r[name][k] for r in selected) for k in selected[0][name]} for name in ['metrics','delta_msp_pp']}))
    tradeoffs=[]
    for r in (x for x in rows if x['score']=='entropy'):
        baseline=next(x for x in rows if x['score']=='msp' and all(x[k]==r[k] for k in ['label','month','variant','group']))
        for q,b in zip(r['matched'],baseline['matched'],strict=True):
            assert q['target_known_retention']==b['target_known_retention']
            tradeoffs.append(dict(**{k:r[k] for k in ['label','month','variant','group']},target_known_retention=q['target_known_retention'],
                named_far_delta_pp=100*(q['named_false_accept']-b['named_false_accept']),
                accepted_known_accuracy_delta_pp=100*(q['accepted_known_accuracy']-b['accepted_known_accuracy'])))
    assert len(means)==24 and len(tradeoffs)==160
    report=dict(status='stage_complete',rows=rows,means=means,tradeoffs=tradeoffs,validations=study['validations'],
        new_fits=0,model_input_conditions=20,score_evaluations=40,all_msp_arrays_exact=True,all_class_metrics_unchanged=True,
        aggregation='Unweighted March/April/May means; original checkpoints, temperatures and February-only score thresholds.',
        limitations=study['plan']['limitations'],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (root/'deadline_entropy_transfer/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for row in means:
        if row['group']=='all':print(json.dumps({k:row[k] for k in ['label','variant','score','metrics','delta_msp_pp']}))
    print('TRADEOFFS',json.dumps(dict(count=len(tradeoffs),far_lower=sum(x['named_far_delta_pp']<0 for x in tradeoffs),accepted_accuracy_lower=sum(x['accepted_known_accuracy_delta_pp']<0 for x in tradeoffs))))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
