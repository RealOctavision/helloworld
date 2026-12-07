"""Fixed MSP/entropy comparison using completed 500ms teachers' stored logits."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
from run_frozen_rejector import read_npz
from run_deadline_score_probe import ranking_scores
from run_deadline_teacher_ensemble import evaluate_scores, VALIDATION_SHA
from run_quic22_week47 import evaluate_quic22
from run_teacher_outlier_exposure import MONTH_HASHES

READ=lambda p:json.loads(Path(p).read_text())


def metric_replay(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        return max((metric_replay(actual[k],v) for k,v in expected.items()),default=0.)
    if isinstance(expected,list):
        assert len(actual)==len(expected)
        return max((metric_replay(a,b) for a,b in zip(actual,expected)),default=0.)
    if isinstance(expected,float):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)
        return abs(actual-expected)
    assert actual==expected
    return 0.


def saved_scores(values,temperature):
    assert np.array_equal(values['logits'].argmax(1),values['pred'])
    computed=ranking_scores(torch.from_numpy(values['logits']),temperature)
    error=float(np.max(np.abs(computed['msp']-values['confidence'])))
    assert error<=2e-6,error
    # Retain the original MSP byte values; only the entropy score is new.
    return dict(msp=values['confidence'],entropy=computed['entropy']),error


def main(seed):
    base=Path(__file__).resolve().parent;root=base/'current_runtime_results'
    source=root/'deadline_teacher_500ms_adaptation' if seed==42 else root/f'deadline_teacher_500ms_seed_confirmation/seed{seed}'
    study=READ(source/'summary.json');assert study['status']=='stage_complete' and study['plan']['config']['seed']==seed
    out=root/f'deadline_teacher500_entropy/seed{seed}';out.parent.mkdir(exist_ok=True);out.mkdir(exist_ok=False)
    temperature=study['calibration']['temperature'];names=READ(base/'evaluation/open_set_manifest.json');runner.legacy.CLASSES=names['classes']
    valpath=root/'expanded/validation.npz';assert runner.legacy.digest(valpath)==VALIDATION_SHA
    val=read_npz(valpath);assert len(val['id'])==4000 and np.char.startswith(val['date'],'202502').all()
    path=source/'validation_predictions.npz';assert runner.legacy.digest(path)==study['validation_predictions_sha256']
    validation=read_npz(path);assert all(np.array_equal(validation[k],val[k]) for k in ['id','y'])
    plan=dict(seed=seed,checkpoint_sha256=study['record']['checkpoint_sha256'],summary_sha256=runner.legacy.digest(source/'summary.json'),new_model_fits=0,new_model_forwards=0,new_entropy_thresholds=1,
        methods=['msp','entropy'],protocol='OriginalFebruarytemperature; savedMSP baseline. Normalizednegativeentropy, February-only10thquantile threshold. Unchanged classifier predictions; no evaluation-based threshold/modelselection.',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,__import__('run_deadline_score_probe').__file__,__import__('run_deadline_teacher_ensemble').__file__,__import__('run_quic22_week47').__file__]},
        limitations=['Observed adaptive CESNET cohorts; not independent generalization.','All cohort rows, outside classes may be pretraining/OE exposed.','Entropy is a ranking score, not calibrated known-class membership probability. Matchedretention uses testlabels for diagnostics only.'])
    runner.atomic_json(out/'plan.json',plan);torch.set_num_threads(1)
    values,error=saved_scores(validation,temperature);thresholds={k:float(np.quantile(v,.1,method='lower')) for k,v in values.items()}
    assert thresholds['msp']==study['calibration']['rejection_threshold']
    calibration=dict(temperature=temperature,thresholds=thresholds,validation_msp_max_abs_error=error,known_retention={k:float((v>=thresholds[k]).mean()) for k,v in values.items()})
    runner.atomic_json(out/'calibration.json',calibration);rows=[]
    for ref in study['rows']:
        cohort=ref['cohort'];old=cohort=='QUIC22_Week47'
        datafile=root/'cross_period_quic22/cohort_raw.npz' if old else base/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(datafile)==('f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232' if old else MONTH_HASHES[cohort])
        with np.load(datafile,allow_pickle=False) as z:data={k:z[k] for k in ['id','y','app']}
        path=source/(cohort+'_predictions.npz');assert runner.legacy.digest(path)==ref['predictions_sha256'];predictions=read_npz(path)
        assert all(np.array_equal(predictions[k],data[k]) for k in ['id','y'])
        values,error=saved_scores(predictions,temperature);groups={}
        for method,scores in values.items():
            if old:groups[method]=evaluate_quic22(data,predictions['pred'],scores,thresholds[method],READ(root/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes'])
            else:groups[method]=evaluate_scores(data,predictions['pred'],scores,thresholds[method],names['app_names'],dict(all=np.ones(len(scores),bool)))
        metric_error=metric_replay(groups['msp']['all'],ref['groups']['all'])
        assert groups['msp']['all']['metrics']==groups['entropy']['all']['metrics']
        destination=out/(cohort+'_scores.npz');np.savez_compressed(destination,id=data['id'],y=data['y'],pred=predictions['pred'],**values)
        rows.append(dict(cohort=cohort,groups=groups,saved_msp_arrays_unchanged=True,msp_metric_max_abs_error=metric_error,msp_max_abs_error=error,scores_sha256=runner.legacy.digest(destination)))
        print('TEACHER500_ENTROPY',seed,cohort,json.dumps({k:dict(fixed_named_far=v['all']['breakdown']['named_unknown_apps']['accept_rate'],named_far90=next(x['named_false_accept'] for x in v['all']['matched'] if x['target_known_retention']==.9)) for k,v in groups.items()}),flush=True)
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,calibration=calibration,rows=rows))
    print('TEACHER500_ENTROPY_COMPLETE',seed,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[42,43,44],required=True);a=p.parse_args();main(a.seed)
