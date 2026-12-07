"""Read frozen-model rejection scores without changing class predictions."""
import hashlib
import json
from pathlib import Path
import statistics


def metrics(group):
    q=next(x for x in group['matched'] if x['target_known_retention']==.9)
    return dict(f1=group['metrics']['natural']['macro_f1'],known_retention=group['operating']['known_coverage'],
        fixed_named_far=group['breakdown']['named_unknown_apps']['accept_rate'],
        fixed_accepted_known_accuracy=group['operating']['accepted_known_accuracy'],
        named_far90=q['named_false_accept'],accepted_known_accuracy90=q['accepted_known_accuracy'],
        background_far90=q['background_false_accept'],named_auroc=group['named_auroc'])


def main(root):
    source=root/'deadline_score_probe/summary.json';study=json.loads(source.read_text())
    assert study['status']=='stage_complete' and len(study['rows'])==20
    rows=[]
    for condition in study['rows']:
        assert condition['msp_arrays_exact'] and condition['class_metrics_unchanged']
        for score,groups in condition['groups'].items():
            for group in ['all','without_prior_exact_development_inputs' if condition['month']=='202410' else 'without_original_exact_negative_training_inputs']:
                original=metrics(condition['groups']['msp'][group]);value=metrics(groups[group])
                assert original['f1']==value['f1']
                rows.append(dict(label=condition['label'],month=condition['month'],variant=condition['variant'],score=score,
                    group=group,metrics=value,delta_msp_pp={k:100*(value[k]-original[k]) for k in value},
                    matched=groups[group]['matched']))
    assert len(rows)==120
    means=[]
    for label in ['clean_frozen','joint_low_size_lr']:
        for variant in ['baseline','size0.95','size1.05']:
            for score in ['msp','entropy','margin']:
                for group in ['all','without_original_exact_negative_training_inputs']:
                    selected=[r for r in rows if (r['label'],r['variant'],r['score'],r['group'])==(label,variant,score,group) and r['month']!='202410']
                    assert len(selected)==3
                    means.append(dict(label=label,variant=variant,score=score,group=group,
                        **{name:{k:statistics.mean(r[name][k] for r in selected) for k in selected[0][name]}
                           for name in ['metrics','delta_msp_pp']}))
    report=dict(status='stage_complete',rows=rows,means=means,validations=study['validations'],
        model_input_conditions=20,score_evaluations=60,all_msp_arrays_exact=True,all_class_metrics_unchanged=True,
        aggregation='Unweighted March/April/May means; fixed checkpoints, temperatures and February-only score thresholds.',
        limitations=study['plan']['limitations'],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (root/'deadline_score_probe/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for row in means:
        if row['group']=='all':print(json.dumps({k:row[k] for k in ['label','variant','score','metrics','delta_msp_pp']}))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
