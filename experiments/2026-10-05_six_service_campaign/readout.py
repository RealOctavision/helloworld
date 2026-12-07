"""Summarize registered comparisons; do not fit or select from test results."""
import csv
import json
from pathlib import Path
import statistics

from train import write_json,utc

HERE=Path(__file__).resolve().parent


def collect():
    main=json.loads((HERE/'main_results.json').read_text()) if (HERE/'main_results.json').exists() else {}
    extra=json.loads((HERE/'followup_results.json').read_text()) if (HERE/'followup_results.json').exists() else {}
    prefixes=json.loads((HERE/'prefix_results.json').read_text()) if (HERE/'prefix_results.json').exists() else {}
    rep=json.loads((HERE/'representation_results.json').read_text()) if (HERE/'representation_results.json').exists() else {}
    opt=json.loads((HERE/'optimization_results.json').read_text()) if (HERE/'optimization_results.json').exists() else {}
    privileged=json.loads((HERE/'privileged_results.json').read_text()) if (HERE/'privileged_results.json').exists() else {}
    semi=json.loads((HERE/'semi_results.json').read_text()) if (HERE/'semi_results.json').exists() else {}
    prefix_rep=json.loads((HERE/'prefix_representation_results.json').read_text()) if (HERE/'prefix_representation_results.json').exists() else {}
    budget_teachers=json.loads((HERE/'budget_teacher_results.json').read_text()) if (HERE/'budget_teacher_results.json').exists() else {}
    volumes=json.loads((HERE/'volume_results.json').read_text()) if (HERE/'volume_results.json').exists() else {}
    prefix_semi=json.loads((HERE/'prefix_semi_results.json').read_text()) if (HERE/'prefix_semi_results.json').exists() else {}
    robustness=json.loads((HERE/'robustness_results.json').read_text()) if (HERE/'robustness_results.json').exists() else {}
    rows=[];paired=[]
    comparisons=[('original_full30',30,key,{**arms,**extra.get(key,{}),**rep.get(key,{}),**opt.get(key,{}),**semi.get(key,{}),**budget_teachers.get(key,{}),**volumes.get(key,{})}) for key,arms in main.items()]
    comparisons.extend(('common_prefix',int(key.split('_')[0].removeprefix('packet')),key,{**arms,**privileged.get(key,{}),**prefix_rep.get(key,{}),**prefix_semi.get(key,{})}) for key,arms in prefixes.items())
    comparisons.extend(('common_prefix',5,key,arms) for key,arms in robustness.items())
    for cohort,packet_count,prefix,merged in comparisons:
        for arm,path in merged.items():
            p=Path(path);m=json.loads((p/'metrics.json').read_text())
            seed=m['config']['seed'];budget=m['config']['budget']
            test=json.loads((p/'test_march.json').read_text()) if (p/'test_march.json').exists() else None
            rows.append(dict(cohort=cohort,packet_count=packet_count,comparison=prefix,seed=seed,budget=budget,arm=arm,path=str(p),
                development_macro_f1=100*m['validation']['macro_f1'],development_accuracy=100*m['validation']['accuracy'],
                march_macro_f1=100*test['metrics']['macro_f1'] if test else None,
                march_accuracy=100*test['metrics']['accuracy'] if test else None,
                parameters=m['inference_parameters'],training_parameters=m['parameters'],training_seconds=m['training_seconds'],
                training_rows=m['training_rows'],development_rows=m['validation_rows'],epochs=m['epochs_run']))
            if 'original_unique_labelled_training_rows' in m['config']:
                rows[-1].update(unique_manual_training_rows=m['config']['original_unique_labelled_training_rows'],
                    input_regime=m['config']['input_regime'],planned_optimizer_updates=m['config']['planned_optimizer_updates'])
            if 'unique_training_inputs' in m['config']:rows[-1]['unique_training_inputs']=m['config']['unique_training_inputs']
        for arm in merged:
            if arm.endswith('_KD') or arm.endswith('_selectedKD') or arm.endswith('_privilegedKD') or arm.endswith('_selectedteacherKD'):
                baseline=arm.replace('_selectedteacherKD','_CE').replace('_selectedKD','_CE').replace('_privilegedKD','_CE').replace('_KD','_CE')
                if baseline not in merged:continue
                c=json.loads((Path(merged[baseline])/'metrics.json').read_text())
                k=json.loads((Path(merged[arm])/'metrics.json').read_text())
                # Auxiliary feature projections consume no classifier RNG: the
                # baseline's shared inference core is initialized identically.
                initial_same=c['binding']['initial_parameter_sha256']==k['binding']['initial_parameter_sha256']
                if not k['config']['feature_weight'] and not initial_same:raise ValueError('Unmatched student initialization')
                ct=Path(merged[baseline])/'test_march.json';kt=Path(merged[arm])/'test_march.json'
                test_gain=None
                if ct.exists() and kt.exists():
                    test_gain=100*(json.loads(kt.read_text())['metrics']['macro_f1']-json.loads(ct.read_text())['metrics']['macro_f1'])
                paired.append(dict(cohort=cohort,packet_count=packet_count,comparison=prefix,seed=seed,budget=budget,arm=arm,baseline=baseline,
                    development_gain_pp=100*(k['validation']['macro_f1']-c['validation']['macro_f1']),march_gain_pp=test_gain,
                    exact_full_initialization_matched=initial_same,feature_projection_only_added=bool(k['config']['feature_weight'])))
    return rows,paired


def aggregate(rows,metric,keys):
    groups={}
    for row in rows:
        if row[metric] is not None:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    out=[]
    for key,items in sorted(groups.items()):
        values=[x[metric] for x in items]
        expected=set(range(45,55)) if items[0]['arm'].startswith('robust_') else {42,43,44}
        out.append(dict(zip(keys,key),metric=metric,n=len(values),seeds=sorted(x['seed'] for x in items),
            mean=statistics.mean(values),seed_sd=statistics.stdev(values) if len(values)>1 else None,
            minimum=min(values),maximum=max(values),positive_seeds=sum(v>0 for v in values) if 'gain' in metric else None,
            all_three_seeds_present=len(values)==3 and set(x['seed'] for x in items)=={42,43,44},
            expected_seed_count=len(expected),all_expected_seeds_present=len(values)==len(expected) and set(x['seed'] for x in items)==expected))
    return out


def main():
    rows,paired=collect();aggregates=[]
    for metric in ['development_macro_f1','march_macro_f1']:
        aggregates.extend(aggregate(rows,metric,['cohort','packet_count','budget','arm']))
    for metric in ['development_gain_pp','march_gain_pp']:
        aggregates.extend(aggregate(paired,metric,['cohort','packet_count','budget','arm','baseline']))
    records=list((HERE/'results').glob('*/metrics.json'))
    total=sum(json.loads(p.read_text())['training_seconds'] for p in records)
    result=dict(updated_utc=utc(),registered_rows=rows,paired_KD=paired,aggregates=aggregates,
        complete_fit_count=len(records),total_fit_seconds=total,
        complete_comparisons=len({(r['cohort'],r['packet_count'],r['seed'],r['budget']) for r in rows}),
        interpretation=['Seed SD describes sampling/initialization run variation, not a confidence interval; robust arms have ten new seeds separately from the three discovery seeds',
            'Development scores selected checkpoints/settings; March scores are temporal holdout for this campaign',
            'The budget50/200 main runs inherit budget1000 tuning and are not strict total-label-budget experiments',
            'Different six-class task from the earlier twenty-class task; absolute scores are not model-improvement proof',
            'Original full30 and common-prefix cohorts differ; compare packet counts only within the common-prefix cohort',
            'Lower prefix label budgets inherit full30/high-budget settings and are not strict total-label-cost claims',
            'All fits including pilots/failures are retained; total_fit_seconds excludes data preparation and cached-target inference'])
    write_json(HERE/'comparison_readout.json',result)
    for name,data in [('comparisons.csv',rows),('paired_KD.csv',paired),('aggregates.csv',aggregates)]:
        if not data:continue
        columns=list(dict.fromkeys(k for row in data for k in row))
        with (HERE/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(data)
    print(json.dumps(dict(complete_fits=len(records),registered_comparisons=result['complete_comparisons'],fit_minutes=round(total/60,2))))


if __name__=='__main__':main()
