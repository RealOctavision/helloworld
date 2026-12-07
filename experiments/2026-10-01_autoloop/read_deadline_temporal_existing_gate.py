"""Saved-score cascade: January entropy gate, temporal-mixture class prediction."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_deadline_teacher_ensemble import ANCHORS,evaluate_scores
from run_quic22_week47 import evaluate_quic22
from run_quic22_teacher_input_crossover import COHORTS

LOCAL=Path(__file__).resolve().parent;ROOT=LOCAL/'current_runtime_results'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def accepted_flips(y,old,new,accepted):
    keep=(y>=0)&accepted;count=int(keep.sum());assert count>0
    old_ok=old==y;new_ok=new==y
    gained=int((keep&~old_ok&new_ok).sum());lost=int((keep&old_ok&~new_ok).sum())
    delta=float(new_ok[keep].mean()-old_ok[keep].mean())
    assert abs(delta-(gained-lost)/count)<1e-14
    return dict(accepted_known=count,old_wrong_new_right=gained,old_right_new_wrong=lost,net_correct=gained-lost,accuracy_gain_pp=100*delta)


def rejection_equal(a,b):
    assert a['breakdown']==b['breakdown'] and a['named_auroc']==b['named_auroc']
    assert {k:v for k,v in a['operating'].items() if k!='accepted_known_accuracy'}=={k:v for k,v in b['operating'].items() if k!='accepted_known_accuracy'}
    assert [{k:v for k,v in x.items() if k!='accepted_known_accuracy'} for x in a['matched']]==[{k:v for k,v in x.items() if k!='accepted_known_accuracy'} for x in b['matched']]


def baseline_replay(a,b):
    # Cross-platform summation: AUROC and fractional-tie weighted means only.
    assert {k:v for k,v in a.items() if k not in ['named_auroc','matched']}=={k:v for k,v in b.items() if k not in ['named_auroc','matched']}
    errors=[abs(a['named_auroc']-b['named_auroc'])]
    weighted=['accepted_known_accuracy','outside_false_accept','background_false_accept','named_false_accept']
    am,bm=a.get('matched',[]),b.get('matched',[]);assert len(am)==len(bm)
    for x,y in zip(am,bm):
        assert x.keys()==y.keys() and {k:v for k,v in x.items() if k not in weighted}=={k:v for k,v in y.items() if k not in weighted}
        errors.extend(abs(x[k]-y[k]) for k in weighted)
    assert max(errors)<=2e-15
    return max(errors)


def main():
    out=ROOT/'deadline_temporal_existing_gate_readout';out.mkdir(exist_ok=False)
    receipt=READ(LOCAL/'deadline_temporal_confirmation_analysis_manifest.json')
    reference_path=ROOT/'deadline_temporal_mixture_seed_confirmation/readout.json'
    assert SHA(reference_path)==receipt['files'][str(reference_path.relative_to(LOCAL))]['sha256']
    reference=READ(reference_path);names=READ(ROOT/'evaluation/open_set_manifest.json');runner.legacy.CLASSES=names['classes']
    app_codes=READ(ROOT/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes']
    identity={str(reference_path.relative_to(LOCAL)):SHA(reference_path)};studies={};oldstudies={};thresholds={}
    for seed in [42,43,44]:
        prefix='deadline_temporal_mixture_pilot' if seed==42 else f'deadline_temporal_mixture_seed_confirmation/seed{seed}'
        path=ROOT/prefix/'summary.json';assert SHA(path)==reference['source_sha256'][str(path.relative_to(ROOT))]
        studies[seed]=READ(path);oldpath=ROOT/f'deadline500_entropy_control/seed{seed}/summary.json'
        assert SHA(oldpath)==studies[seed]['plan']['source_and_data_sha256'][str(oldpath.relative_to(ROOT))]
        oldstudies[seed]=old=READ(oldpath);assert old['status']=='stage_complete' and old['checkpoint_sha256']==ANCHORS[seed]
        vp=oldpath.parent/'validation_predictions.npz';assert SHA(vp)==old['validation_sha256'];v=read_npz(vp)
        threshold=old['calibration']['thresholds']['entropy'];assert len(v['id'])==4000 and (v['y']>=0).all()
        assert threshold==float(np.quantile(v['entropy'],.1,method='lower')) and float((v['entropy']>=threshold).mean())==old['calibration']['known_retention']['entropy']
        thresholds[seed]=threshold
        for p in [path,oldpath,vp]:identity[str(p.relative_to(LOCAL))]=SHA(p)
    for name in ['code/runner.py','code/pilot_train.py','code/generalization_lab.py','code/run_monthly_open_set.py','code/run_scaled_open_set.py','code/run_deadline_teacher_ensemble.py','code/run_quic22_week47.py','code/analyze_matched_coverage.py']:
        path=LOCAL/Path(name).name;assert SHA(path)==studies[42]['plan']['source_and_data_sha256'][name];identity[path.name]=SHA(path)
    plan=dict(seeds=[42,43,44],deadline_ms=500,new_neural_fits=0,new_scalar_fits=0,new_model_forwards=0,conditions=12,
        protocol='OldJanuaryteacher entropy andfixedFebruary threshold decideacceptance; temporalmixtureteacher predictsclass onlyforacceptedflows. Savedpredictions only. Compare old andnewselfgates; matchedretention90 isdiagnostic, never deployed.',
        model_calls='Original/temporal alone1forward. Hybrid1+oldgate acceptfraction; known/unknown andartificial50/50 cohorts reported, no measuredthroughput claim.',
        limitations=['Adaptive analysis onalreadyobserved CESNET cohorts; not independentnetwork/future validation.','Original exact-input exclusion isnot repeated forselectivegate; publicpretraining/categoryexposure andnear duplicates remain.','Two storedteachers andconditional secondforward are required for deployment.','Eachseed hasitsown fixedFebruary threshold. Matchedretention uses fractional scoreties andevaluation labels onlyfor diagnosis.'],source_sha256=identity,reader_sha256=SHA(Path(__file__)))
    runner.atomic_json(out/'plan.json',plan);rows=[]
    for cohort,expected in COHORTS.items():
        old_period=cohort=='QUIC22_Week47';path=ROOT/'cross_period_quic22/cohort_raw.npz' if old_period else LOCAL/f'evaluation/open_set_{cohort}.npz'
        assert SHA(path)==expected
        with np.load(path,allow_pickle=False) as a:data={k:a[k] for k in ['id','y','app']}
        assert len(data['id'])==len(np.unique(data['id']))==200000;known=data['y']>=0
        for seed in [42,43,44]:
            original=next(r for r in oldstudies[seed]['rows'] if r['cohort']==cohort)
            temporal=next(r for r in studies[seed]['rows'] if r['cohort']==cohort and r['deadline_ms']==500)
            oldpath=ROOT/f'deadline500_entropy_control/seed{seed}/{cohort}_predictions.npz'
            prefix='deadline_temporal_mixture_pilot' if seed==42 else f'deadline_temporal_mixture_seed_confirmation/seed{seed}'
            newpath=ROOT/prefix/f'{cohort}_500_predictions.npz'
            assert SHA(oldpath)==original['predictions_sha256'] and SHA(newpath)==temporal['predictions_sha256']
            old,new=read_npz(oldpath),read_npz(newpath)
            assert all(np.array_equal(a[k],data[k]) for a in [old,new] for k in ['id','y'])
            threshold=thresholds[seed];new_threshold=studies[seed]['calibrations']['500']['thresholds']['entropy']
            def evaluate(pred,score,th):
                if old_period:return evaluate_quic22(data,pred,score,th,app_codes)['all']
                return evaluate_scores(data,pred,score,th,names['app_names'],{'all':np.ones(len(pred),bool)})['all']
            baseline=evaluate(old['pred'],old['entropy'],threshold);replay_error=baseline_replay(baseline,original['groups']['entropy']['all'])
            hybrid=evaluate(new['pred'],old['entropy'],threshold);rejection_equal(baseline,hybrid)
            own=temporal['groups']['entropy']['all'];assert hybrid['metrics']==own['metrics']
            variants={};accepted=old['entropy']>=threshold
            for name,group,pred,mask in [('original',baseline,old['pred'],accepted),('temporal',own,new['pred'],new['entropy']>=new_threshold),('hybrid',hybrid,new['pred'],accepted)]:
                selected=known&mask;metric=runner.metrics(data['y'][selected],pred[selected]);operating=group['operating'];matched=next(q for q in group['matched'] if q['target_known_retention']==.9)
                assert metric['accuracy']==operating['accepted_known_accuracy']
                variants[name]=dict(group=group,accepted_known_metrics=metric,flat=dict(f1=group['metrics']['natural']['macro_f1'],known_retention=operating['known_coverage'],named_far_fixed=group['breakdown']['named_unknown_apps']['accept_rate'],accepted_accuracy_fixed=operating['accepted_known_accuracy'],accepted_macro_f1_fixed=metric['macro_f1'],named_far90=matched['named_false_accept'],accepted_accuracy90=matched['accepted_known_accuracy'],model_calls_known=1+operating['known_coverage'] if name=='hybrid' else 1.,model_calls_unknown=1+operating['unknown_false_accept'] if name=='hybrid' else 1.,model_calls_artificial5050=1+operating['coverage'] if name=='hybrid' else 1.))
            row=dict(seed=seed,cohort=cohort,cohort_sha256=expected,source_predictions={str(oldpath.relative_to(ROOT)):original['predictions_sha256'],str(newpath.relative_to(ROOT)):temporal['predictions_sha256']},variants=variants,acceptance_unchanged=True,baseline_replay_max_abs_error=replay_error,accepted_flips=accepted_flips(data['y'],old['pred'],new['pred'],accepted))
            rows.append(row);print('TEMPORAL_GATE_RESULT',json.dumps(dict(seed=seed,cohort=cohort,**row['accepted_flips'])),flush=True)
    assert len(rows)==12
    seed_means=[];means=[];paired=[]
    for period,cohorts in [('2025_MarchMay',['202503','202504','202505']),('2022_Week47',['QUIC22_Week47'])]:
        for model in ['original','temporal','hybrid']:
            seeds=[]
            for seed in [42,43,44]:
                group=[r['variants'][model]['flat'] for r in rows if r['seed']==seed and r['cohort'] in cohorts];assert len(group)==len(cohorts)
                entry=dict(period=period,model=model,seed=seed,**{k:statistics.mean(v[k] for v in group) for k in group[0]});seeds.append(entry);seed_means.append(entry)
            means.append(dict(period=period,model=model,**{k:statistics.mean(v[k] for v in seeds) for k in group[0]}))
        for measure in ['accepted_accuracy_fixed','accepted_macro_f1_fixed','accepted_accuracy90']:
            gains=[]
            for seed in [42,43,44]:
                a=next(x for x in seed_means if x['period']==period and x['seed']==seed and x['model']=='hybrid');b=next(x for x in seed_means if x['period']==period and x['seed']==seed and x['model']=='original');gains.append(100*(a[measure]-b[measure]))
            paired.append(dict(period=period,measure=measure,mean_gain_pp=statistics.mean(gains),seed42_gain_pp=gains[0],seed43_gain_pp=gains[1],seed44_gain_pp=gains[2]))
    assert len(means)==6 and len(seed_means)==18 and len(paired)==6
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,means=means,seed_means=seed_means,paired=paired))
    for name,data in [('means.csv',means),('seed_means.csv',seed_means),('paired.csv',paired)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print('TEMPORAL_GATE_COMPLETE',len(rows),flush=True)


def self_check():
    y=np.array([0,1,0,-1,1]);old=np.array([0,0,1,0,1]);new=np.array([1,1,0,1,0]);mask=np.array([1,1,1,1,0],bool)
    r=accepted_flips(y,old,new,mask);assert r['accepted_known']==3 and r['old_wrong_new_right']==2 and r['old_right_new_wrong']==1 and r['net_correct']==1
    assert accepted_flips(y,old,old,mask)['net_correct']==0
    baseline_replay(dict(named_auroc=.9,accepted=3),dict(named_auroc=np.nextafter(.9,1),accepted=3))
    try:baseline_replay(dict(named_auroc=.9,accepted=3),dict(named_auroc=.9,accepted=4))
    except AssertionError:pass
    else:raise AssertionError('Changed acceptance count passed the replay check')
    print('PASS: fixedgate accepted-only flips, unknown/rejected exclusion, unchangedclassifier invariant')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');a=p.parse_args();self_check() if a.self_check else main()
