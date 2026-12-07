"""Aggregate the fixed three-seed temporal experiment using saved predictions only."""
import csv,hashlib,json,statistics
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped
from run_monthly_open_set import input_keys
from run_deadline_temporal_confirmation import baseline_grid

LOCAL=Path(__file__).resolve().parent
ROOT=LOCAL/'current_runtime_results'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
MEASURES=['f1','known_retention','named_far_fixed','named_far90','accepted_known_accuracy90']


def new_seed_diagnostic(seed,study,refs):
    assert study['status']=='stage_complete' and study['record']['epochs_run']==20 and study['parameters_unchanged_during_evaluation']
    assert READ(ROOT/f'deadline_temporal_mixture_seed_confirmation_seed{seed}_process.json')['exit_code']==0
    assert SHA(ROOT/f'deadline_temporal_mixture_seed{seed}_references.json')==study['plan']['reference_sha256']
    baseline_grid(study['rows']);baselines=baseline_grid(refs['baselines'])
    work=LOCAL/f'deadline_temporal_data/seed{seed}'
    assert SHA(work/'data_manifest.json')==study['plan']['source_and_data_sha256'][f'deadline_temporal_data/seed{seed}/data_manifest.json']
    manifest=READ(work/'data_manifest.json')
    runner.legacy.CLASSES=manifest['classes']
    jan_path=ROOT/f'scaled_size_mixture/seed{seed}/mix25/train_seed{seed}.npz';mix_path=work/f'train_seed{seed}.npz'
    assert SHA(jan_path)==manifest['january_augmented_source_sha256']
    assert SHA(mix_path)==study['plan']['source_and_data_sha256'][f'deadline_temporal_data/seed{seed}/train_seed{seed}.npz']
    jan,mix=read_npz(jan_path),read_npz(mix_path)
    keys=np.unique(np.concatenate([input_keys(jan['X']),input_keys(cropped(jan['X'],1000)),input_keys(cropped(mix['X'],1000))]))
    rows=[];loaded=None
    for row in study['rows']:
        c,d=row['cohort'],row['deadline_ms'];ref=baselines[c,d];assert row['baseline']==ref
        if loaded!=c:
            path=ROOT/'cross_period_quic22/cohort_raw.npz' if c=='QUIC22_Week47' else LOCAL/f'evaluation/open_set_{c}.npz'
            assert SHA(path)==study['plan']['cohort_sha256'][c];raw=read_npz(path);loaded=c
        path=ROOT/f'deadline_temporal_mixture_seed_confirmation/seed{seed}/{c}_{d}_predictions.npz'
        assert SHA(path)==row['predictions_sha256'];new=read_npz(path)
        bp=ROOT/ref['predictions_path'];assert SHA(bp)==ref['predictions_sha256'];old=read_npz(bp)
        assert all(np.array_equal(new[k],raw[k]) and np.array_equal(old[k],raw[k]) for k in ['id','y'])
        known=raw['y']>=0
        for label,a,expected in [('temporal',new,row['groups']['msp']['all']),('january',old,ref['groups']['msp'])]:
            metric=runner.metrics(raw['y'][known],a['pred'][known]);assert metric['confusion_matrix']==expected['metrics']['natural']['confusion_matrix']
        keep=known&~np.isin(input_keys(cropped(raw['X'],d)),keys);assert keep.any()
        a=runner.metrics(raw['y'][keep],new['pred'][keep]);b=runner.metrics(raw['y'][keep],old['pred'][keep])
        rows.append(dict(cohort=c,deadline_ms=d,known_total=int(known.sum()),retained_known=int(keep.sum()),temporal_f1=a['macro_f1'],january_f1=b['macro_f1'],gain_pp=100*(a['macro_f1']-b['macro_f1']),support=a['support'],supported_classes=sum(v>0 for v in a['support'])))
    return dict(rows=rows,unique_training_input_vectors=len(keys),policy='Same exclusion mask for bothmodels; exact clipped inputs from sharedJanuary full/1s or temporalmixture1s. Publicpretraining, February calibration andnear duplicates not audited.')


def main():
    out=ROOT/'deadline_temporal_mixture_seed_confirmation';pilot=ROOT/'deadline_temporal_mixture_pilot'
    studies={42:READ(pilot/'summary.json')};pilot_readout=READ(pilot/'readout.json')
    assert pilot_readout['source_summary_sha256']==SHA(pilot/'summary.json')
    receipt=READ(LOCAL/'deadline_temporal_mixture_analysis_manifest.json')
    assert SHA(pilot/'readout.json')==receipt['files']['current_runtime_results/deadline_temporal_mixture_pilot/readout.json']['sha256']
    # Reuse the completed pilot verification; only the two new seeds need prediction replays.
    exact={42:pilot_readout['exact_input_diagnostic']};rows=[];records=[]
    for seed in [42,43,44]:
        if seed!=42:
            studies[seed]=READ(out/f'seed{seed}/summary.json');refs=READ(ROOT/f'deadline_temporal_mixture_seed{seed}_references.json')
            exact[seed]=new_seed_diagnostic(seed,studies[seed],refs)
        study=studies[seed];config=study['plan']['config'];base=studies[42]['plan']['config']
        assert {k:v for k,v in config.items() if k not in ['seed','continuation_checkpoint_sha256']}=={k:v for k,v in base.items() if k not in ['seed','continuation_checkpoint_sha256']}
        records.append(dict(seed=seed,selected_epoch=study['record']['selected_epoch'],optimization_seconds=study['record']['optimization_seconds'],checkpoint_sha256=study['record']['checkpoint_sha256']))
        for r in study['rows']:
            for model,groups in [('temporal50',{k:v['all'] for k,v in r['groups'].items()}),('january',r['baseline']['groups'])]:
                for score,g in groups.items():
                    q=next(x for x in g['matched'] if x['target_known_retention']==.9)
                    rows.append(dict(seed=seed,model=model,score=score,cohort=r['cohort'],deadline_ms=r['deadline_ms'],f1=g['metrics']['natural']['macro_f1'],known_retention=g['operating']['known_coverage'],named_far_fixed=g['breakdown']['named_unknown_apps']['accept_rate'],named_far90=q['named_false_accept'],accepted_known_accuracy90=q['accepted_known_accuracy']))
    assert len(rows)==85
    seed_means=[];means=[];paired=[]
    for period,cohorts in [('2025_MarchMay',['202503','202504','202505']),('2022_Week47',['QUIC22_Week47'])]:
        for d in [500,1000]:
            for score in ['msp','entropy']:
                arms={}
                for model in ['january','temporal50']:
                    selected=[]
                    for seed in [42,43,44]:
                        part=[r for r in rows if r['seed']==seed and r['deadline_ms']==d and r['score']==score and r['model']==model and r['cohort'] in cohorts]
                        if not part:continue
                        assert len(part)==len(cohorts)
                        v=dict(seed=seed,period=period,deadline_ms=d,score=score,model=model,**{k:statistics.mean(r[k] for r in part) for k in MEASURES})
                        seed_means.append(v);selected.append(v)
                    if len(selected)!=3:continue
                    arms[model]=selected
                    means.append(dict(period=period,deadline_ms=d,score=score,model=model,**{k:statistics.mean(v[k] for v in selected) for k in MEASURES}))
                if len(arms)==2:
                    for k in MEASURES:
                        gains=[100*(a[k]-b[k]) for a,b in zip(arms['temporal50'],arms['january'])]
                        assert [a['seed'] for a in arms['temporal50']]==[b['seed'] for b in arms['january']]==[42,43,44]
                        paired.append(dict(period=period,deadline_ms=d,score=score,measure=k,mean_gain_pp=statistics.mean(gains),seed42_gain_pp=gains[0],seed43_gain_pp=gains[1],seed44_gain_pp=gains[2],minimum_gain_pp=min(gains),maximum_gain_pp=max(gains)))
    assert len(seed_means)==43 and len(means)==14 and len(paired)==30
    result=dict(status='stage_complete',records=records,source_sha256={str((pilot/'summary.json' if seed==42 else out/f'seed{seed}/summary.json').relative_to(ROOT)):SHA(pilot/'summary.json' if seed==42 else out/f'seed{seed}/summary.json') for seed in studies},reader_sha256=SHA(Path(__file__)),means=means,seed_means=seed_means,paired=paired,exact_input_diagnostic=exact,rows=rows,weighting='Equal seeds and equal3recentmonths; oldcohort separate. Partial1sbaselineentropy not aggregated.',limitations=studies[43]['plan']['limitations'])
    (out/'readout.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,data in [('means.csv',means),('seed_means.csv',seed_means),('paired.csv',paired)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
