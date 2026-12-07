"""Three-seed paired readout, retaining the seed42 matched-coverage diagnosis."""
import json
from pathlib import Path
import statistics
import numpy as np
from sklearn.metrics import roc_auc_score
import runner
from analyze_matched_coverage import matched_retention, TARGETS

READ = lambda p: json.loads(Path(p).read_text())
SEEDS = [42, 43, 44]
LABELS = ['Deadline_teacher_full', 'Deadline_teacher_1000ms']


def paired(old, new):
    assert len(old) == len(new) == 3
    delta = [b-a for a,b in zip(old,new)]
    describe = lambda v:dict(values=v, mean=statistics.mean(v), sd=statistics.stdev(v), minimum=min(v), maximum=max(v))
    return dict(full=describe(old), one_second=describe(new), paired_delta=describe(delta))


def main():
    root = Path(__file__).resolve().parent; local = root / 'current_runtime_results'
    folder = local / 'deadline_teacher_seed_confirmation'
    seed42 = READ(local / 'deadline_teacher_adaptation/summary.json')
    extra = READ(folder / 'summary.json'); prior = READ(local / 'matched_coverage/summary.json')
    assert seed42['status'] == extra['status'] == prior['status'] == 'stage_complete'
    rows = [dict(r,seed=42) for r in seed42['rows'] if r['input_mode'] == '1000ms']
    rows += [r for seed in ['43','44'] for r in extra['seeds'][seed]['rows']]
    lookup = {(r['seed'],r['label'],r['month']):r for r in rows}; assert len(rows) == len(lookup) == 18
    matched = {(42,r['label'],r['month']):r for r in prior['rows']
        if r['label'] in LABELS and r['month'] != '202410' and r['group'] == 'all'}
    assert len(matched) == 6
    fixed_comparisons, coverage_comparisons, auroc_comparisons = {}, {}, {}
    for month in ['202503','202504','202505']:
        cohort_path = root / f'evaluation/open_set_{month}.npz'; cohort_sha = runner.legacy.digest(cohort_path)
        with np.load(cohort_path, allow_pickle=False) as z: data = {k:z[k] for k in ['id','y','app']}
        y = data['y']; known = y >= 0; named = (~known) & ~np.isin(data['app'], [0,51,52]); relevant = known | named
        for seed in SEEDS:
            for label in LABELS:
                record = lookup[seed,label,month]; assert record['data_sha256'] == cohort_sha
                if seed == 42: continue  # Already computed and hash-verified in the saved matched-coverage study.
                path = folder / f'seed{seed}' / label / month / 'predictions.npz'
                assert runner.legacy.digest(path) == record['predictions_sha256']
                with np.load(path, allow_pickle=False) as z: prediction = dict(z)
                assert all(np.array_equal(prediction[k],data[k]) for k in ['id','y'])
                conf = prediction['confidence']; pred = prediction['pred']
                matched[seed,label,month] = dict(seed=seed,label=label,month=month,
                    named_outside_auroc=float(roc_auc_score(known[relevant],conf[relevant])),
                    matched=[matched_retention(y,pred,conf,data['app'],q) for q in TARGETS])
        fixed_comparisons[month] = {}
        getters = dict(known_f1=lambda x:x['metrics']['natural']['macro_f1'],
            named_far=lambda x:x['breakdown']['named_unknown_apps']['accept_rate'],
            known_retention=lambda x:x['operating']['known_coverage'],
            accepted_known_accuracy=lambda x:x['operating']['accepted_known_accuracy'])
        for group in ['all','without_exact_negative_training_inputs']:
            fixed_comparisons[month][group] = {metric:paired(*[
                [get(lookup[seed,label,month]['groups'][group]) for seed in SEEDS] for label in LABELS])
                for metric,get in getters.items()}
        coverage_comparisons[month] = {str(q):{metric:paired(*[
            [matched[seed,label,month]['matched'][i][metric] for seed in SEEDS] for label in LABELS])
            for metric in ['named_false_accept','accepted_known_accuracy']}
            for i,q in enumerate(TARGETS)}
        auroc_comparisons[month] = paired(*[[matched[seed,label,month]['named_outside_auroc'] for seed in SEEDS] for label in LABELS])
    assert len(matched) == 18
    result = dict(status='stage_complete', seeds=SEEDS, fixed=fixed_comparisons,
        matched_coverage=coverage_comparisons, named_auroc=auroc_comparisons,
        matched_rows=[dict(r,seed=s) for (s,_,_),r in matched.items()],
        script_sha256=runner.legacy.digest(__file__),
        source_summary_sha256={str(p.relative_to(local)):runner.legacy.digest(p) for p in
            [local/'deadline_teacher_adaptation/summary.json',folder/'summary.json',local/'matched_coverage/summary.json']},
        interpretation='Values and sample SD across three downstream seeds, paired within seed; no p-values or independent-network claims. Matched-retention thresholds are diagnostic only.',
        limitations=extra['plan']['limitations'])
    runner.atomic_json(folder / 'three_seed_summary.json', result)
    for month in fixed_comparisons:
        print(month, json.dumps(dict(fixed={k:{'full':v['full']['mean'],'one_second':v['one_second']['mean'],'delta':v['paired_delta']['values']} for k,v in fixed_comparisons[month]['all'].items()},
            named_far_at90=coverage_comparisons[month]['0.9']['named_false_accept'])),flush=True)


if __name__ == '__main__':
    check = paired([1.,2.,3.],[2.,4.,6.]); assert check['paired_delta']['values'] == [1.,2.,3.] and check['paired_delta']['mean'] == 2
    main()
