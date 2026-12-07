"""Compare the two component fits with frozen and fully trainable references."""
import hashlib
import json
from pathlib import Path
import statistics
from read_trainable_encoding import metrics


def main(root):
    root = root.resolve()
    read = lambda path: json.loads((root/path).read_text())
    study = read('deadline_selective_encoding/summary.json')
    full = read('deadline_trainable_encoding/summary.json')
    prior = read('deadline_trainable_encoding/readout.json')
    assert study['status'] == full['status'] == prior['status'] == 'stage_complete'
    assert len(study['rows']) == 2
    full_clean = next(r for r in full['rows'] if r['role'] == 'clean')
    rows = []
    fits = []
    for run in study['rows']:
        assert run['record']['initial_sha256'] == full_clean['record']['initial_sha256']
        relative = Path(run['run_dir']).relative_to('/content/quic_autoloop_20261001')
        changes = read(relative/'embedding_changes.json')
        for component in ['size', 'ipt']:
            assert (changes[component+'_embedding.weight']['changed_elements'] > 0) == (component == run['role'])
        fits.append(dict(role=run['role'], selected_epoch=run['record']['selected_epoch'],
            validation_f1=run['record']['val']['macro_f1'], checkpoint_sha256=run['record']['checkpoint_sha256'], changes=changes))
        for month, result in run['months'].items():
            for variant, groups in result['groups'].items():
                for group in ['all', 'without_prior_exact_development_inputs' if month == '202410' else 'without_original_exact_negative_training_inputs']:
                    reference = next(r for r in prior['rows'] if r['role'] == 'clean' and
                        (r['month'], r['variant'], r['group']) == (month, variant, group))
                    full_group = full_clean['months'][month]['groups'][variant][group]
                    assert groups[group]['rows'] == full_group['rows']
                    assert metrics(full_group) == reference['trainable']
                    value = metrics(groups[group])
                    rows.append(dict(role=run['role'], month=month, variant=variant, group=group,
                        frozen=reference['frozen'], both=reference['trainable'], selective=value,
                        delta_frozen_pp={k:100*(value[k]-reference['frozen'][k]) for k in value},
                        delta_both_pp={k:100*(value[k]-reference['trainable'][k]) for k in value}))
    assert len(rows) == 40
    means = []
    for role in ['size', 'ipt']:
        for variant in ['baseline', 'size0.95', 'size1.05']:
            for group in ['all', 'without_original_exact_negative_training_inputs']:
                selected = [r for r in rows if (r['role'], r['variant'], r['group']) == (role, variant, group) and r['month'] != '202410']
                assert len(selected) == 3
                means.append(dict(role=role, variant=variant, group=group,
                    **{label:{k:statistics.mean(r[label][k] for r in selected) for k in selected[0][label]}
                       for label in ['frozen', 'both', 'selective', 'delta_frozen_pp', 'delta_both_pp']}))
    sources = ['deadline_selective_encoding/summary.json', 'deadline_trainable_encoding/summary.json', 'deadline_trainable_encoding/readout.json']
    report = dict(status='stage_complete', fits=fits, means=means, rows=rows,
        aggregation='Unweighted March/April/May means; paired single-initialization and single-order component screening.',
        limitations=study['plan']['limitations'],
        source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources})
    (root/'deadline_selective_encoding/readout.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(fits=fits, means=[m for m in means if m['group']=='all'],
        historical=[r for r in rows if r['month']=='202410' and r['group']=='all']), indent=2))


if __name__ == '__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results')
