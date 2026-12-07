"""Paired shorter-window deltas across the three fixed teacher checkpoints."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev
from run_deadline_teacher_ensemble import ANCHORS


def main():
    root=Path(__file__).resolve().parent/'current_runtime_results';out=root/'deadline_latency_seed_confirmation'
    read=lambda p:json.loads(p.read_text())
    studies={42:read(root/'deadline_latency_budget/summary.json'),**{seed:read(out/f'seed{seed}/summary.json') for seed in [43,44]}}
    names=read(root/'scaled_size_mixture/seed42/mix25/data_manifest.json')['classes']
    rows=[];pairs=[];classes=[]
    for seed,study in studies.items():
        assert study['status']=='stage_complete' and study['plan']['checkpoint_sha256']==ANCHORS[seed]
        for deadline in [250,500,1000]:
            subset=[r for r in study['rows'] if r['deadline_ms']==deadline];assert len(subset)==3
            rows.append(dict(seed=seed,deadline_ms=deadline,
                f1=mean(r['groups']['all']['metrics']['natural']['macro_f1'] for r in subset),
                named_far90=mean(r['groups']['all']['matched'][2]['named_false_accept'] for r in subset),
                fixed_named_far=mean(r['groups']['all']['breakdown']['named_unknown_apps']['accept_rate'] for r in subset),
                fixed_known_retention=mean(r['groups']['all']['operating']['known_coverage'] for r in subset),
                mean_wait_ms=mean(r['wait_known_ms']['mean'] for r in subset)))
            if deadline==1000:continue
            for current in subset:
                baseline=next(r for r in study['rows'] if r['month']==current['month'] and r['deadline_ms']==1000)
                assert current['data_sha256']==baseline['data_sha256']
                a=current['groups']['all'];b=baseline['groups']['all']
                pairs.append(dict(seed=seed,month=current['month'],deadline_ms=deadline,f1_delta_pp=100*(a['metrics']['natural']['macro_f1']-b['metrics']['natural']['macro_f1']),
                    named_far90_delta_pp=100*(a['matched'][2]['named_false_accept']-b['matched'][2]['named_false_accept'])))
                for i,name in enumerate(names):
                    classes.append(dict(seed=seed,month=current['month'],deadline_ms=deadline,app=name,
                        f1_delta_pp=100*(a['metrics']['natural']['f1'][i]-b['metrics']['natural']['f1'][i]),
                        recall_delta_pp=100*(a['metrics']['natural']['recall'][i]-b['metrics']['natural']['recall'][i])))
    aggregates=[]
    for deadline in [250,500,1000]:
        subset=[r for r in rows if r['deadline_ms']==deadline]
        assert len({r['mean_wait_ms'] for r in subset})==1
        aggregates.append(dict(deadline_ms=deadline,**{k:mean(r[k] for r in subset) for k in ['f1','named_far90','fixed_named_far','fixed_known_retention','mean_wait_ms']},
            f1_seed_sd=stdev(r['f1'] for r in subset),named_far90_seed_sd=stdev(r['named_far90'] for r in subset)))
    class_means=[]
    for deadline in [250,500]:
        for name in names:
            subset=[r for r in classes if r['deadline_ms']==deadline and r['app']==name];assert len(subset)==9
            class_means.append(dict(deadline_ms=deadline,app=name,**{k:mean(r[k] for r in subset) for k in ['f1_delta_pp','recall_delta_pp']}))
    for filename,table in [('comparison.csv',rows),('paired_deltas.csv',pairs),('class_deltas.csv',class_means)]:
        with (out/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    record=dict(status='stage_complete',seed_monthly_means=rows,aggregates=aggregates,paired_deltas=pairs,class_deltas=class_means,
        interpretation='Average each model across three months, then equally across three seeds. SD is across three seed means; not an independent-test confidence interval. Same observed cohorts and earlier1000ms-selected models; shorterbudget choices remain exploratory.')
    (out/'readout.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(aggregates,indent=2))
    for d in [250,500]:print('WORST_CLASSES',d,sorted([r for r in class_means if r['deadline_ms']==d],key=lambda r:r['f1_delta_pp'])[:5])


if __name__=='__main__':main()
