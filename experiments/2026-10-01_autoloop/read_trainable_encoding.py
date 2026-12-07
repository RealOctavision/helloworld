"""Read the completed two-arm study against the original frozen-table references."""
import hashlib
import json
from pathlib import Path
import statistics


def metrics(group):
    return dict(f1=group['metrics']['natural']['macro_f1'],known_retention=group['operating']['known_coverage'],
        named_far=group['breakdown']['named_unknown_apps']['accept_rate'],
        named_far90=next(m['named_false_accept'] for m in group['matched'] if m['target_known_retention']==.9))


def main(root):
    read=lambda name:json.loads((root/name/'summary.json').read_text())
    new=read('deadline_trainable_encoding');clean=read('deadline_encoding_student')
    joint=read('deadline_encoding_joint_mix25');stress=read('deadline_encoding_size_stress')
    assert new['status']=='stage_complete' and len(new['rows'])==2
    rows=[]
    for run in new['rows']:
        for month,result in run['months'].items():
            for variant,groups in result['groups'].items():
                if run['role']=='joint':old=joint['rows'][0]['months'][month]['groups'][variant]
                elif month=='202410':old=clean['rows'][0]['months'][month]['groups']
                else:
                    old=next(x['groups'] for x in (stress['clean'] if variant=='baseline' else stress['rows'])
                        if x['role']=='learned' and x['month']==month and (variant=='baseline' or x['variant']==variant))
                for name in ['all','without_prior_exact_development_inputs' if month=='202410' else 'without_original_exact_negative_training_inputs']:
                    assert groups[name]['rows']==old[name]['rows']
                    before,after=metrics(old[name]),metrics(groups[name])
                    rows.append(dict(role=run['role'],month=month,variant=variant,group=name,frozen=before,trainable=after,
                        delta_pp={k:100*(after[k]-before[k]) for k in before}))
    assert len(rows)==40
    means=[]
    for role in ['clean','joint']:
        for variant in ['baseline','size0.95','size1.05']:
            for group in ['all','without_original_exact_negative_training_inputs']:
                selected=[x for x in rows if x['role']==role and x['variant']==variant and x['group']==group and x['month']!='202410']
                assert len(selected)==3
                means.append(dict(role=role,variant=variant,group=group,**{label:{k:statistics.mean(x[label][k] for x in selected)
                    for k in selected[0][label]} for label in ['frozen','trainable','delta_pp']}))
    report=dict(status='stage_complete',means=means,rows=rows,
        fits=[dict(role=r['role'],selected_epoch=r['record']['selected_epoch'],validation_f1=r['record']['val']['macro_f1'],
            checkpoint_sha256=r['record']['checkpoint_sha256']) for r in new['rows']],
        limitations=new['plan']['limitations'],aggregation='Unweighted March/April/May means. One fixed initialization and sampling order perrecipe; adaptive screening.',
        source_sha256={name:hashlib.sha256((root/name/'summary.json').read_bytes()).hexdigest() for name in
            ['deadline_trainable_encoding','deadline_encoding_student','deadline_encoding_joint_mix25','deadline_encoding_size_stress']})
    (root/'deadline_trainable_encoding/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(fits=report['fits'],means=[m for m in means if m['group']=='all'],historical=[r for r in rows if r['month']=='202410' and r['group']=='all']),indent=2))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
