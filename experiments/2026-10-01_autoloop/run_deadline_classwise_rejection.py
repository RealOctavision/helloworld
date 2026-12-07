"""One fixed predicted-class threshold policy on saved 500ms predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_deadline_teacher_ensemble import evaluate_scores, ANCHORS, VALIDATION_SHA
from run_quic22_week47 import evaluate_quic22
from run_teacher_outlier_exposure import MONTH_HASHES

READ=lambda p:json.loads(Path(p).read_text())


def thresholds(pred,confidence,classes=20):
    pred=np.asarray(pred);confidence=np.asarray(confidence)
    assert pred.shape==confidence.shape and np.isfinite(confidence).all()
    assert ((pred>=0)&(pred<classes)).all() and ((confidence>=0)&(confidence<=1)).all()
    counts=np.bincount(pred,minlength=classes);assert (counts>=20).all(),counts
    return np.array([np.quantile(confidence[pred==k],.1,method='lower') for k in range(classes)]),counts


def score(values,cutoffs):
    margin=values['confidence'].astype(np.float64)-cutoffs[values['pred']]
    result=.5+.5*margin
    assert ((result>=0)&(result<=1)).all()
    assert np.array_equal(result>=.5,values['confidence']>=cutoffs[values['pred']])
    return result


def main():
    base=Path(__file__).resolve().parent;root=base/'current_runtime_results';out=root/'deadline_classwise_rejection'
    plan=READ(base/'deadline_classwise_rejection_plan.json');assert plan['status']=='planned'
    folders={42:root/'deadline_latency_budget',**{seed:root/f'deadline_latency_seed_confirmation/seed{seed}' for seed in [43,44]}}
    studies={seed:READ(folder/'summary.json') for seed,folder in folders.items()}
    for seed,study in studies.items():assert study['status']=='stage_complete' and study['plan']['checkpoint_sha256']==ANCHORS[seed]
    names=READ(base/'evaluation/open_set_manifest.json');runner.legacy.CLASSES=names['classes'];assert len(runner.legacy.CLASSES)==20
    valpath=root/'expanded/validation.npz';assert runner.legacy.digest(valpath)==VALIDATION_SHA
    val=read_npz(valpath);assert len(val['id'])==4000 and np.char.startswith(val['date'],'202502').all()
    out.mkdir(exist_ok=False)
    plan=dict(plan,source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,__import__('run_deadline_teacher_ensemble').__file__,__import__('run_quic22_week47').__file__]},
        summary_sha256={str(seed):runner.legacy.digest(folder/'summary.json') for seed,folder in folders.items()})
    runner.atomic_json(out/'plan.json',plan);calibrations={}
    for seed,folder in folders.items():
        path=folder/'validation_500.npz';assert runner.legacy.digest(path)==studies[seed]['validation_artifacts'][path.name]
        values=read_npz(path);assert all(np.array_equal(values[k],val[k]) for k in ['id','y'])
        cuts,counts=thresholds(values['pred'],values['confidence']);scores=score(values,cuts)
        calibrations[str(seed)]=dict(cutoffs=cuts.tolist(),predicted_bucket_counts=counts.tolist(),known_retention=float((scores>=.5).mean()),validation_predictions_sha256=runner.legacy.digest(path))
        print('CLASSWISE_CALIBRATION',seed,'min_bucket',counts.min(),'retention',calibrations[str(seed)]['known_retention'],flush=True)
    runner.atomic_json(out/'calibrations.json',calibrations);rows=[]
    for cohort,sha in {**MONTH_HASHES,'QUIC22_Week47':'f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'}.items():
        oldperiod=cohort=='QUIC22_Week47'
        path=root/'cross_period_quic22/cohort_raw.npz' if oldperiod else base/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(path)==sha
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in ['id','y','app']}
        assert len(data['id'])==200000 and (data['y']>=0).sum()==100000
        for seed,folder in folders.items():
            if oldperiod:
                directory=root/'deadline_staged_quic22' if seed==42 else root/f'deadline_staged_quic22_seed_confirmation/seed{seed}'
                study=READ(directory/'summary.json');assert study['status']=='stage_complete' and study['plan']['checkpoint_sha256']==ANCHORS[seed]
                reference=next(r for r in study['rows'] if r['label']=='500');source=directory/'500_predictions.npz'
            else:
                reference=next(r for r in studies[seed]['rows'] if r['month']==cohort and r['deadline_ms']==500);source=root/reference['predictions_path']
            assert runner.legacy.digest(source)==reference['predictions_sha256']
            values=read_npz(source);assert all(np.array_equal(values[k],data[k]) for k in ['id','y'])
            scores=score(values,np.array(calibrations[str(seed)]['cutoffs']))
            if oldperiod:groups=evaluate_quic22(data,values['pred'],scores,.5,READ(root/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes'])
            else:groups=evaluate_scores(data,values['pred'],scores,.5,names['app_names'],dict(all=np.ones(len(scores),bool)))
            assert groups['all']['metrics']==reference['groups']['all']['metrics']
            accepted=scores>=.5;old=values['confidence']>=studies[seed]['calibrations']['500']['rejection_threshold']
            perclass=[]
            for k,name in enumerate(runner.legacy.CLASSES):
                mask=data['y']==k
                perclass.append(dict(name=name,rows=int(mask.sum()),retention=float(accepted[mask].mean()),baseline_retention=float(old[mask].mean()),correct_accepted_rate=float((accepted[mask]&(values['pred'][mask]==k)).mean()),baseline_correct_accepted_rate=float((old[mask]&(values['pred'][mask]==k)).mean())))
            row=dict(seed=seed,cohort=cohort,groups=groups,baseline=reference['groups']['all'],per_true_class=perclass,source_predictions_sha256=reference['predictions_sha256'])
            rows.append(row);a=groups['all'];print('CLASSWISE_RESULT',seed,cohort,json.dumps(dict(retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'],named_far90=next(x['named_false_accept'] for x in a['matched'] if x['target_known_retention']==.9))),flush=True)
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,calibrations=calibrations,rows=rows))
    print('CLASSWISE_REJECTION_COMPLETE',len(rows),flush=True)


def self_check():
    pred=np.repeat([0,1],20);confidence=np.concatenate([np.arange(20)/100,np.arange(20)/100+.5])
    cuts,counts=thresholds(pred,confidence,classes=2)
    np.testing.assert_array_equal(cuts,[.01,.51]);assert counts.tolist()==[20,20]
    values=dict(pred=np.array([0,1,0,1]),confidence=np.array([.01,.51,0.,.5]))
    assert (score(values,cuts)>=.5).tolist()==[True,True,False,False]
    print('PASS: predicted-class buckets, lower quantile, inclusive boundary and bounded margin score')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    else:main()
