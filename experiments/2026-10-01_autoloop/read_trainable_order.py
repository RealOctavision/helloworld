"""Paired order summaries; each order shares initialization/data and is not an independent seed."""
import hashlib
import json
from pathlib import Path
import statistics
from read_score_probe import metrics


def main(root):
    read=lambda name:json.loads((root/name/'summary.json').read_text())
    new=read('deadline_trainable_order');old=read('deadline_encoding_order')
    base=read('deadline_trainable_encoding');base_scores=read('deadline_entropy_transfer')
    clean=read('deadline_encoding_student');joint=read('deadline_encoding_joint_mix25');stress=read('deadline_encoding_size_stress')
    assert new['status']=='stage_complete' and len(new['rows'])==4
    assert new['control_replay']['status']=='first_epoch_matches_original'
    assert new['targets']==base['targets']==old['targets']
    rows=[];fits=[]
    for run in [dict(r,repeat=0) for r in base['rows']]+new['rows']:
        repeat,role=run['repeat'],run['role']
        if repeat:
            control=next(r for r in old['rows'] if (r['repeat'],r['role'])==(repeat,role))
            for k in ['known_shuffle_seed','outside_draw_seed']:
                assert run['config'][k]==control['config'][k]
            assert run['record']['initial_sha256']==control['record']['initial_sha256']
        fits.append(dict(repeat=repeat,role=role,selected_epoch=run['record']['selected_epoch'],validation_f1=run['record']['val']['macro_f1'],checkpoint_sha256=run['record']['checkpoint_sha256']))
        for month,result in run['months'].items():
            for variant,groups in result['groups'].items():
                if repeat:
                    frozen=control['months'][month]['groups'][variant]
                    scores=result['score_groups'][variant]
                    receipt=result['score_files'][variant]
                    assert receipt['msp_arrays_exact'] and receipt['class_metrics_unchanged']
                else:
                    if role=='joint':frozen=joint['rows'][0]['months'][month]['groups'][variant]
                    elif month=='202410':frozen=clean['rows'][0]['months'][month]['groups']
                    else:frozen=next(x['groups'] for x in (stress['clean'] if variant=='baseline' else stress['rows']) if x['role']=='learned' and x['month']==month and (variant=='baseline' or x['variant']==variant))
                    row=next(r for r in base_scores['rows'] if (r['label'],r['month'],r['variant'])==(role+'_trainable',month,variant))
                    assert row['msp_arrays_exact'] and row['class_metrics_unchanged'];scores=row['groups']
                for name in ['all','without_prior_exact_development_inputs' if month=='202410' else 'without_original_exact_negative_training_inputs']:
                    assert groups[name]['rows']==frozen[name]['rows']==scores['entropy'][name]['rows']
                    before,after,entropy=metrics(frozen[name]),metrics(scores['msp'][name]),metrics(scores['entropy'][name])
                    assert after==metrics(groups[name]) and after['f1']==entropy['f1']
                    rows.append(dict(repeat=repeat,role=role,month=month,variant=variant,group=name,frozen_msp=before,trainable_msp=after,trainable_entropy=entropy,
                        trainable_minus_frozen_pp={k:100*(after[k]-before[k]) for k in before},entropy_minus_msp_pp={k:100*(entropy[k]-after[k]) for k in after}))
    assert len(rows)==120 and len(fits)==6
    per_order=[]
    labels=['frozen_msp','trainable_msp','trainable_entropy','trainable_minus_frozen_pp','entropy_minus_msp_pp']
    for repeat in [0,1,2]:
        for role in ['clean','joint']:
            for variant in ['baseline','size0.95','size1.05']:
                for group in ['all','without_original_exact_negative_training_inputs']:
                    selected=[r for r in rows if (r['repeat'],r['role'],r['variant'],r['group'])==(repeat,role,variant,group) and r['month']!='202410']
                    assert len(selected)==3
                    per_order.append(dict(repeat=repeat,role=role,variant=variant,group=group,**{label:{k:statistics.mean(x[label][k] for x in selected) for k in selected[0][label]} for label in labels}))
    aggregate=[]
    for role in ['clean','joint']:
        for variant in ['baseline','size0.95','size1.05']:
            for group in ['all','without_original_exact_negative_training_inputs']:
                selected=[r for r in per_order if (r['role'],r['variant'],r['group'])==(role,variant,group)];assert len(selected)==3
                values={label:{k:[x[label][k] for x in selected] for k in selected[0][label]} for label in labels}
                aggregate.append(dict(role=role,variant=variant,group=group,**{label:{k:dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v),min=min(v),max=max(v)) for k,v in a.items()} for label,a in values.items()}))
    assert len(per_order)==36 and len(aggregate)==12
    report=dict(status='stage_complete',rows=rows,per_order=per_order,aggregate=aggregate,fits=fits,
        new_fits=4,new_model_input_conditions=40,new_score_evaluations=80,total_order_pairs=3,
        limitations=new['plan']['limitations'],aggregation='Equal means across March/April/May within each order, then descriptive mean/SD across three related samplingorders; no independent seed or data claim.',
        source_sha256={n:hashlib.sha256((root/n/'summary.json').read_bytes()).hexdigest() for n in ['deadline_trainable_order','deadline_encoding_order','deadline_trainable_encoding','deadline_entropy_transfer','deadline_encoding_student','deadline_encoding_joint_mix25','deadline_encoding_size_stress']})
    (root/'deadline_trainable_order/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'fits':fits,'means':[r for r in aggregate if r['group']=='all']},indent=2))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
