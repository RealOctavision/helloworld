"""Compare the preselected lower SIZE learning rate with existing paired controls."""
import hashlib
import json
from pathlib import Path
import statistics
from read_trainable_encoding import metrics


def main(root):
    root = root.resolve()
    read = lambda path: json.loads((root/path).read_text())
    study = read('deadline_size_lr/summary.json')
    previous = read('deadline_selective_encoding/summary.json')
    prior = read('deadline_selective_encoding/readout.json')
    assert study['status'] == previous['status'] == prior['status'] == 'stage_complete'
    assert len(study['rows']) == 1
    run = study['rows'][0]
    previous_size = next(r for r in previous['rows'] if r['role'] == 'size')
    assert run['record']['initial_sha256'] == previous_size['record']['initial_sha256']
    rows = []
    for month, result in run['months'].items():
        for variant, groups in result['groups'].items():
            for group in ['all', 'without_prior_exact_development_inputs' if month == '202410' else 'without_original_exact_negative_training_inputs']:
                reference = next(r for r in prior['rows'] if r['role'] == 'size' and
                    (r['month'],r['variant'],r['group']) == (month,variant,group))
                previous_group = previous_size['months'][month]['groups'][variant][group]
                assert groups[group]['rows'] == previous_group['rows']
                assert metrics(previous_group) == reference['selective']
                value = metrics(groups[group])
                rows.append(dict(month=month,variant=variant,group=group,low_lr=value,
                    frozen=reference['frozen'],both=reference['both'],size_lr1=reference['selective'],
                    delta_frozen_pp={k:100*(value[k]-reference['frozen'][k]) for k in value},
                    delta_size_lr1_pp={k:100*(value[k]-reference['selective'][k]) for k in value}))
    assert len(rows) == 20
    means = []
    for variant in ['baseline','size0.95','size1.05']:
        for group in ['all','without_original_exact_negative_training_inputs']:
            selected = [r for r in rows if (r['variant'],r['group']) == (variant,group) and r['month'] != '202410']
            assert len(selected) == 3
            means.append(dict(variant=variant,group=group,
                **{label:{k:statistics.mean(r[label][k] for r in selected) for k in selected[0][label]}
                   for label in ['frozen','both','size_lr1','low_lr','delta_frozen_pp','delta_size_lr1_pp']}))
    sources = ['deadline_size_lr/summary.json','deadline_selective_encoding/summary.json','deadline_selective_encoding/readout.json']
    run_dir = Path(run['run_dir']).relative_to('/content/quic_autoloop_20261001')
    changes = read(run_dir/'embedding_changes.json')
    assert changes['size_embedding.weight']['changed_elements'] > 0 and changes['ipt_embedding.weight']['changed_elements'] == 0
    report = dict(status='stage_complete',means=means,rows=rows,
        fit=dict(selected_epoch=run['record']['selected_epoch'],validation_f1=run['record']['val']['macro_f1'],
            checkpoint_sha256=run['record']['checkpoint_sha256'],changes=changes,optimizer_groups=read(run_dir/'optimizer_groups.json')),
        aggregation='Unweighted March/April/May means; matched single-order, single-initialization, one preselected rate.',
        limitations=study['plan']['limitations'],source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources})
    (root/'deadline_size_lr/readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(fit=report['fit'],means=[m for m in means if m['group']=='all'],historical=[r for r in rows if r['month']=='202410' and r['group']=='all']),indent=2))


if __name__ == '__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
