"""Compare joint SIZE augmentation at low lookup LR with existing controls."""
import hashlib
import json
from pathlib import Path
import statistics
from read_trainable_encoding import metrics


def main(root):
    root = root.resolve()
    read = lambda path: json.loads((root/path).read_text())
    study = read('deadline_size_lr_joint/summary.json')
    clean = read('deadline_size_lr/summary.json')
    clean_readout = read('deadline_size_lr/readout.json')
    full = read('deadline_trainable_encoding/summary.json')
    joint_readout = read('deadline_trainable_encoding/readout.json')
    assert all(x['status']=='stage_complete' for x in [study,clean,clean_readout,full,joint_readout])
    assert len(study['rows'])==len(clean['rows'])==1
    run = study['rows'][0]
    full_joint = next(r for r in full['rows'] if r['role']=='joint')
    assert run['record']['initial_sha256']==clean['rows'][0]['record']['initial_sha256']==full_joint['record']['initial_sha256']
    rows = []
    for month,result in run['months'].items():
        for variant,groups in result['groups'].items():
            for group in ['all','without_prior_exact_development_inputs' if month=='202410' else 'without_original_exact_negative_training_inputs']:
                same = lambda r:(r['month'],r['variant'],r['group'])==(month,variant,group)
                clean_ref = next(r for r in clean_readout['rows'] if same(r))
                joint_ref = next(r for r in joint_readout['rows'] if r['role']=='joint' and same(r))
                clean_group = clean['rows'][0]['months'][month]['groups'][variant][group]
                full_group = full_joint['months'][month]['groups'][variant][group]
                assert groups[group]['rows']==clean_group['rows']==full_group['rows']
                assert metrics(clean_group)==clean_ref['low_lr'] and metrics(full_group)==joint_ref['trainable']
                value = metrics(groups[group])
                row = dict(month=month,variant=variant,group=group,joint_low_lr=value,
                    clean_frozen=clean_ref['frozen'],clean_low_lr=clean_ref['low_lr'],
                    joint_frozen=joint_ref['frozen'],joint_full=joint_ref['trainable'])
                for name in ['clean_frozen','clean_low_lr','joint_frozen','joint_full']:
                    row['delta_'+name+'_pp']={k:100*(value[k]-row[name][k]) for k in value}
                rows.append(row)
    assert len(rows)==20
    means=[]
    labels=[k for k in rows[0] if k not in ['month','variant','group']]
    for variant in ['baseline','size0.95','size1.05']:
        for group in ['all','without_original_exact_negative_training_inputs']:
            selected=[r for r in rows if (r['variant'],r['group'])==(variant,group) and r['month']!='202410']
            assert len(selected)==3
            means.append(dict(variant=variant,group=group,**{label:{k:statistics.mean(r[label][k] for r in selected)
                for k in selected[0][label]} for label in labels}))
    run_dir=Path(run['run_dir']).relative_to('/content/quic_autoloop_20261001')
    changes=read(run_dir/'embedding_changes.json')
    assert changes['size_embedding.weight']['changed_elements']>0 and changes['ipt_embedding.weight']['changed_elements']==0
    sources=['deadline_size_lr_joint/summary.json','deadline_size_lr/summary.json','deadline_size_lr/readout.json',
        'deadline_trainable_encoding/summary.json','deadline_trainable_encoding/readout.json']
    report=dict(status='stage_complete',means=means,rows=rows,
        fit=dict(selected_epoch=run['record']['selected_epoch'],validation_f1=run['record']['val']['macro_f1'],
            checkpoint_sha256=run['record']['checkpoint_sha256'],changes=changes,optimizer_groups=read(run_dir/'optimizer_groups.json')),
        aggregation='Unweighted March/April/May means; matched original initialization and sampling order; previous controls reused.',
        limitations=study['plan']['limitations'],source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources})
    (root/'deadline_size_lr_joint/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(fit=report['fit'],means=[m for m in means if m['group']=='all'],historical=[r for r in rows if r['month']=='202410' and r['group']=='all']),indent=2))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
