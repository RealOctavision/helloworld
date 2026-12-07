"""Verify saved pilot predictions and compare with the frozen seed42 references."""
import csv,hashlib,json,statistics
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped
from run_monthly_open_set import input_keys

ROOT=Path(__file__).resolve().parent/'current_runtime_results'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def exact_input_diagnostic(study):
    for name in ['deadline_latency_budget/summary.json','deadline_staged_quic22/summary.json']:
        assert SHA(ROOT/name)==study['plan']['source_and_data_sha256'][name]
    local=ROOT.parent;recent=READ(ROOT/'deadline_latency_budget/summary.json');past=READ(ROOT/'deadline_staged_quic22/summary.json')
    jan_path=local/'frozen_public_train_seed42.npz';mix_path=local/'deadline_temporal_data/seed42/train_seed42.npz'
    training_hashes={str(p.relative_to(local)):SHA(p) for p in [jan_path,mix_path]}
    assert training_hashes[str(jan_path.relative_to(local))]=='04a5bab5394eda1ec3e19476fb9f0d178ccab870d2c22666df359b2aa5241033'
    assert training_hashes[str(mix_path.relative_to(local))]==study['plan']['source_and_data_sha256']['deadline_temporal_data/seed42/train_seed42.npz']
    jan=read_npz(jan_path);mix=read_npz(mix_path)
    keys=np.unique(np.concatenate([input_keys(jan['X']),input_keys(cropped(jan['X'],1000)),input_keys(cropped(mix['X'],1000))]))
    rows=[];loaded_cohort=None
    for row in study['rows']:
        cohort,d=row['cohort'],row['deadline_ms'];old=cohort=='QUIC22_Week47'
        if loaded_cohort!=cohort:
            path=ROOT/'cross_period_quic22/cohort_raw.npz' if old else local/f'evaluation/open_set_{cohort}.npz'
            assert SHA(path)==study['plan']['cohort_sha256'][cohort];raw=read_npz(path);loaded_cohort=cohort
        if old:
            ref=next(r for r in past['rows'] if r['label']==str(d));bp=ROOT/f'deadline_staged_quic22/{d}_predictions.npz'
        else:
            ref=next(r for r in recent['rows'] if r['month']==cohort and r['deadline_ms']==d);bp=ROOT/ref['predictions_path']
        assert SHA(bp)==ref['predictions_sha256'];baseline=read_npz(bp)
        with np.load(ROOT/f'deadline_temporal_mixture_pilot/{cohort}_{d}_predictions.npz',allow_pickle=False) as a:
            pred=a['pred'];assert all(np.array_equal(a[k],raw[k]) and np.array_equal(baseline[k],raw[k]) for k in ['id','y'])
        keep=(raw['y']>=0)&~np.isin(input_keys(cropped(raw['X'],d)),keys)
        assert keep.any();a=runner.metrics(raw['y'][keep],pred[keep]);b=runner.metrics(raw['y'][keep],baseline['pred'][keep])
        rows.append(dict(cohort=cohort,deadline_ms=d,known_total=int((raw['y']>=0).sum()),retained_known=int(keep.sum()),temporal_f1=a['macro_f1'],january_f1=b['macro_f1'],gain_pp=100*(a['macro_f1']-b['macro_f1']),support=a['support'],supported_classes=sum(v>0 for v in a['support'])))
    return dict(rows=rows,unique_training_input_vectors=len(keys),policy='Common exclusion for bothmodels: exact clipped model-input match to Januaryaugmented full or1s knowntraining, or temporalmixture1s knowntraining. Februarycalibration/publicpretraining andnear duplicates are not audited. Descriptive restrictedsubset, not an independentdataset.',training_sha256=training_hashes)


def main():
    out=ROOT/'deadline_temporal_mixture_pilot';s=READ(out/'summary.json');refs=READ(ROOT/'deadline_temporal_mixture_references.json')
    assert s['status']=='stage_complete' and READ(ROOT/'deadline_temporal_mixture_pilot_process.json')['exit_code']==0
    assert len(s['rows'])==8 and len({(r['cohort'],r['deadline_ms']) for r in s['rows']})==8
    assert SHA(ROOT/'deadline_temporal_mixture_references.json')==s['plan']['reference_sha256']
    assert s['record']['epochs_run']==20 and s['parameters_unchanged_during_evaluation']
    runner.legacy.CLASSES=READ(ROOT/'deadline_temporal_data/seed42/data_manifest.json')['classes']
    rows=[]
    for r in s['rows']:
        path=out/f"{r['cohort']}_{r['deadline_ms']}_predictions.npz";assert SHA(path)==r['predictions_sha256']
        with np.load(path,allow_pickle=False) as a:
            y,pred=a['y'],a['pred'];known=y>=0;metric=runner.metrics(y[known],pred[known])
        expected=r['groups']['msp']['all']['metrics']['natural'];assert metric['confusion_matrix']==expected['confusion_matrix'] and abs(metric['macro_f1']-expected['macro_f1'])<1e-14
        assert r['baseline']==next(x for x in refs['baselines'] if (x['cohort'],x['deadline_ms'])==(r['cohort'],r['deadline_ms']))
        for model,groups in [('temporal50',{k:v['all'] for k,v in r['groups'].items()}),('january',r['baseline']['groups'])]:
            for score,g in groups.items():
                q=next(x for x in g['matched'] if x['target_known_retention']==.9)
                rows.append(dict(model=model,score=score,cohort=r['cohort'],deadline_ms=r['deadline_ms'],f1=g['metrics']['natural']['macro_f1'],known_retention=g['operating']['known_coverage'],named_far_fixed=g['breakdown']['named_unknown_apps']['accept_rate'],named_far90=q['named_false_accept'],accepted_known_accuracy90=q['accepted_known_accuracy']))
    assert len(rows)==29
    means=[];paired=[];measures=['f1','known_retention','named_far_fixed','named_far90','accepted_known_accuracy90']
    for period,cohorts in [('2025_MarchMay',['202503','202504','202505']),('2022_Week47',['QUIC22_Week47'])]:
        for deadline in [500,1000]:
            for score in ['msp','entropy']:
                arms={}
                for model in ['january','temporal50']:
                    part=[r for r in rows if r['model']==model and r['score']==score and r['deadline_ms']==deadline and r['cohort'] in cohorts]
                    if not part:continue
                    assert len(part)==len(cohorts)
                    arms[model]={k:statistics.mean(r[k] for r in part) for k in measures}
                    means.append(dict(period=period,deadline_ms=deadline,score=score,model=model,**arms[model]))
                if len(arms)==2:paired.append(dict(period=period,deadline_ms=deadline,score=score,**{k+'_gain_pp':100*(arms['temporal50'][k]-arms['january'][k]) for k in measures}))
    assert len(means)==15 and len(paired)==7
    result=dict(status='stage_complete',seed=42,source_summary_sha256=SHA(out/'summary.json'),reader_sha256=SHA(Path(__file__)),selected_epoch=s['record']['selected_epoch'],optimization_seconds=s['record']['optimization_seconds'],checkpoint_sha256=s['record']['checkpoint_sha256'],means=means,paired=paired,exact_input_diagnostic=exact_input_diagnostic(s),limitations=s['plan']['limitations'],weighting='Equal three-month average; one seed42; oldcohort separately. Classificationverified against all8 savedprediction artifacts.')
    (out/'readout.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,data in [('means.csv',means),('paired.csv',paired)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
