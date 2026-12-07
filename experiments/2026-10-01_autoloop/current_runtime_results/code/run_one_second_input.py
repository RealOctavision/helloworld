"""Frozen1000ms input diagnostic with original and February-only adapted calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
import student_width4
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app
from run_monthly_open_set import candidates as monthly_candidates
from run_teacher_outlier_exposure import MONTH_HASHES

READ=lambda p:json.loads(Path(p).read_text())
DEADLINE_MS=1000


def crop(raw):
    if raw.ndim!=3 or raw.shape[1:]!=(3,30) or not np.issubdtype(raw.dtype,np.integer):
        raise ValueError('Expected integer rawPPI N,3,30')
    if (raw[:,0]<0).any() or not np.isin(raw[:,1],[-1,0,1]).all():
        raise ValueError('Invalid rawIPT/DIR')
    keep=(raw[:,1]!=0)&(np.cumsum(raw[:,0],axis=1,dtype=np.int64)<=DEADLINE_MS)
    result=raw*keep[:,None,:]
    return result,np.any(result!=raw,axis=(1,2))


def candidates(root):
    selected=monthly_candidates(root)
    study=READ(root/'teacher_outlier_exposure/summary.json');assert study['status']=='stage_complete'
    for r in study['rows']:
        selected.append(dict(label=r['config']['name'],work=str(root/'scaled_size_mixture/seed42/mix25'),
            run_dir=r['run_dir'],config=r['config'],checkpoint_sha256=r['record']['checkpoint_sha256'],calibration=r['calibration']))
    assert len(selected)==len(set(c['label'] for c in selected))==10
    return selected


def baselines(root):
    result={}
    for r in READ(root/'scaled_open_set/summary.json')['rows']:
        c=r['candidate'];result[('202503',c['label'])]=dict(metrics=r['results']['baseline']['metrics'],operating=r['operating'],breakdown=r['breakdown'],
            checkpoint_sha256=c['checkpoint_sha256'],prediction_sha256=r['results']['baseline']['predictions_sha256'],
            prediction_path=str(Path(c['run_dir'])/'generalization/open_set_202503/baseline_predictions.npz'))
    for name in ['student_outlier_exposure','outlier_data_composition']:
        for r in READ(root/name/'summary.json')['rows']:
            result[('202503',r['config']['name'])]=dict(metrics=r['results']['baseline']['metrics'],operating=r['operating'],breakdown=r['breakdown'],
                checkpoint_sha256=r['record']['checkpoint_sha256'],prediction_sha256=r['results']['baseline']['predictions_sha256'],
                prediction_path=str(Path(r['run_dir'])/'generalization/open_set_202503/baseline_predictions.npz'))
    for r in READ(root/'monthly_open_set/summary.json')['rows']:
        result[(r['month'],r['label'])]=dict(r['groups']['all'],checkpoint_sha256=r['checkpoint_sha256'],prediction_sha256=r['predictions_sha256'],
            prediction_path=str(root/'monthly_open_set'/r['month']/r['label']/'predictions.npz'))
    for r in READ(root/'teacher_outlier_exposure/summary.json')['rows']:
        for month,m in r['months'].items():
            result[(month,r['config']['name'])]=dict(m['groups']['all'],checkpoint_sha256=r['record']['checkpoint_sha256'],
                prediction_sha256=m['results']['baseline']['predictions_sha256'],
                prediction_path=str(Path(r['run_dir'])/'generalization'/f'open_set_{month}/baseline_predictions.npz'))
    return result


def operating(data,pred,confidence,threshold,names):
    return dict(operating=g.rejection_curve(data['y'],pred,confidence,[threshold])[0],
        breakdown=acceptance_by_app(data['app'],data['y'],confidence,threshold,names))


def main(root):
    root=root.resolve();report=root/'one_second_input';report.mkdir(exist_ok=True)
    selected=candidates(root);previous=baselines(root)
    plan=dict(candidates=selected,deadline_ms=DEADLINE_MS,cohort_sha256=MONTH_HASHES,
        validation_sha256='4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,g.__file__,runner.__file__,runner.legacy.__file__,student_width4.__file__,
            __import__('run_monthly_open_set').__file__,__import__('run_teacher_outlier_exposure').__file__,__import__('run_scaled_open_set').__file__]},
        protocol='All10frozenmodels x3months; zero packets whose cumulative RAWIPT exceeds1000ms, thenexistingclip. No training or evaluation-label selection.',
        calibration='Primary originalFebruaryfullprefixcalibration; secondarytemperature and90%retentionthreshold fitonlyon1000ms-cropped originalFebruaryvalidation.',
        prediction_contract='EachpredictionsNPZ follows the exact row order of immutable sourceNPZ identified by data_sha256; contains pred andtwo confidencevectors. SourceIDs/y stored inoriginalcohortNPZ.',
        limitations=['Single downstreamseed42, observedmonths, sameCESNETnetwork, artificial50/50prevalence, outsidecategoriesmayhavebeenexposed.',
            'Deadlineinputdiagnostic only; doesnotbenchmark capture/exportertimeouts or onlineapplication overhead.',
            'Shortrecordedprefix is notproof of onlineflowcompletion. Croppedvalidationcalibration is not an independent calibrationtest.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];datasets={};cohorts={}
    for month,sha in MONTH_HASHES.items():
        p=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(p)==sha
        data=read_npz(p);x,changed=crop(data['X']);assert len(data['id'])==len(np.unique(data['id']))==200000
        assert np.char.startswith(data['date'],month).all()
        data=dict(data,X=x);datasets[month]=(data,changed)
        cohorts[month]=dict(rows=len(x),changed_rows=int(changed.sum()),changed_known_rows=int(changed[data['y']>=0].sum()),
            cropped_raw_sha256=hashlib.sha256(x.astype('<i4').tobytes()).hexdigest(),source_sha256=sha)
    runner.atomic_json(report/'cohorts.json',cohorts)
    rows=[];calibrations={}
    with student_width4.enabled():
        for c in selected:
            runner.atomic_json(report/'progress.json',dict(status='running',current=c['label'],completed=len(rows)))
            model,config,record=g.load_run(Path(c['work']),Path(c['run_dir']),'cuda')
            assert config==c['config'] and record['checkpoint_sha256']==c['checkpoint_sha256']
            vp=Path(c['work'])/'validation.npz';assert runner.legacy.digest(vp)==plan['validation_sha256']
            val=read_npz(vp);vx,val_changed=crop(val['X']);assert np.char.startswith(val['date'],'202502').all()
            vs=g.scores(model,vx,config,'cuda');temperature,cal=g.temperature_fit(vs,val['y']);vc=g.confidence(vs,temperature)
            cal.update(temperature=temperature,rejection_threshold=float(np.quantile(vc,.1,method='lower')),target_known_coverage=.9,
                fit_split='OriginalFebruary known validation after1000ms crop only',changed_validation_rows=int(val_changed.sum()),
                known_f1=runner.metrics(val['y'],vs.argmax(1).numpy())['macro_f1'])
            calibrations[c['label']]=dict(original=c['calibration'],cropped=cal)
            runner.atomic_json(report/'calibrations.json',calibrations)
            for month,(data,changed) in datasets.items():
                assert not np.intersect1d(val['id'],data['id']).size
                baseline=previous[(month,c['label'])];assert baseline['checkpoint_sha256']==c['checkpoint_sha256']
                target=report/month/c['label'];target.mkdir(parents=True,exist_ok=True)
                mp,pp=target/'metrics.json',target/'predictions.npz'
                if mp.exists():
                    row=READ(mp);assert row['predictions_sha256']==runner.legacy.digest(pp);rows.append(row);continue
                bp=Path(baseline['prediction_path']);assert runner.legacy.digest(bp)==baseline['prediction_sha256']
                before=read_npz(bp);assert all(np.array_equal(before[k],data[k]) for k in ['id','y'])
                logits=g.scores(model,data['X'],config,'cuda');pred=logits.argmax(1).numpy()
                conf={n:g.confidence(logits,settings['temperature']) for n,settings in calibrations[c['label']].items()}
                assert np.array_equal(pred[~changed],before['pred'][~changed]),'Unchangedinput predictions differ'
                assert np.allclose(conf['original'][~changed],before['confidence'][~changed],atol=1e-6,rtol=1e-5)
                np.savez_compressed(pp,pred=pred.astype(np.int16),confidence_original=conf['original'],confidence_cropped=conf['cropped'])
                known=data['y']>=0;old_correct=before['pred']==data['y'];new_correct=pred==data['y']
                row=dict(month=month,label=c['label'],checkpoint_sha256=c['checkpoint_sha256'],data_sha256=MONTH_HASHES[month],
                    predictions_sha256=runner.legacy.digest(pp),baseline=baseline,known_metrics=g.known_metrics(data['y'],pred),
                    calibration_results={n:operating(data,pred,conf[n],settings['rejection_threshold'],names) for n,settings in calibrations[c['label']].items()},
                    unchanged_input_predictions_verified=True,predictions_changed=int((before['pred']!=pred).sum()),
                    known_correct_lost=int((known&old_correct&~new_correct).sum()),known_correct_gained=int((known&~old_correct&new_correct).sum()))
                runner.atomic_json(mp,row);rows.append(row)
                runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,cohorts=cohorts,calibrations=calibrations,rows=rows))
                print('ONE_SECOND_RESULT',json.dumps(dict(month=month,label=c['label'],known_f1=row['known_metrics']['natural']['macro_f1'],
                    original=row['calibration_results']['original']['operating'],adapted=row['calibration_results']['cropped']['operating'],
                    named_far={n:a['breakdown']['named_unknown_apps']['accept_rate'] for n,a in row['calibration_results'].items()})),flush=True)
            del model;torch.cuda.empty_cache()
    assert len(rows)==30
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,cohorts=cohorts,calibrations=calibrations,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=30))
    print('ONE_SECOND_COMPLETE',len(rows),flush=True)


def self_check():
    a=np.zeros((3,3,30),dtype=np.int32);a[:,1,:3]=[1,-1,1];a[:,2,:3]=100
    a[0,0,:3]=[0,1000,1];a[1,0,:3]=[0,400,600];a[2,0,:3]=[0,65001,0]
    original=a.copy();x,changed=crop(a)
    assert np.array_equal(a,original) and np.array_equal(changed,[True,False,True])
    assert np.array_equal(x[:,1,:3],[[1,-1,0],[1,-1,1],[1,0,0]])
    assert np.array_equal(crop(x)[0],x) and not x.transpose(0,2,1)[x[:,1]==0].any()
    a[0,0,1]=-1
    try:crop(a)
    except ValueError:pass
    else:raise AssertionError('NegativeIPTaccepted')
    root=Path(__file__).parent/'current_runtime_results';chosen=candidates(root);prior=baselines(root)
    assert all((month,c['label']) in prior for c in chosen for month in MONTH_HASHES)
    print('PASS:1000msinclusive/1001exclusive, rawtimeordering, padding/idempotence,10candidatesand30existingbaselines')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
