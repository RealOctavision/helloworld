"""Frozen current teacher under three shorter observation deadlines; no model fits."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys
from run_teacher_outlier_exposure import MONTH_HASHES
from run_deadline_teacher_ensemble import evaluate_scores,NAME,ANCHORS,VALIDATION_SHA

READ=lambda p:json.loads(Path(p).read_text())
BUDGETS=[100,250,500,1000]


def cropped(raw,deadline):
    assert deadline in BUDGETS
    x=crop(raw)[0]
    return x*((np.cumsum(x[:,0],axis=1,dtype=np.int64)<=deadline)&(x[:,1]!=0))[:,None,:]


def waiting(raw,deadline):
    count=(raw[:,1]!=0).sum(1);elapsed=raw[:,0].sum(1,dtype=np.int64)
    return np.where(count==30,np.minimum(elapsed,deadline),deadline)


def main(root,seed=42):
    assert seed in ANCHORS
    root=root.resolve();out=root/'deadline_latency_budget' if seed==42 else root/'deadline_latency_seed_confirmation'/f'seed{seed}'
    out.parent.mkdir(exist_ok=True);out.mkdir(exist_ok=False)
    budgets=BUDGETS if seed==42 else [250,500,1000]
    work=root/f'scaled_size_mixture/seed{seed}/mix25';run=work/f'runs/seed{seed}_n5000'/NAME
    previous=READ(root/'deadline_teacher_adaptation/summary.json') if seed==42 else READ(root/'deadline_teacher_seed_confirmation/summary.json')['seeds'][str(seed)]
    assert previous['status']=='stage_complete'
    refs={r['month']:r for r in previous['rows'] if r['label']==NAME and r['input_mode']=='1000ms'}
    assert set(refs)==set(MONTH_HASHES)
    val_path=root/'scaled_size_mixture/seed42/mix25/validation.npz';assert runner.legacy.digest(val_path)==VALIDATION_SHA
    assert READ(work/'data_manifest.json')['artifacts']['validation.npz']==VALIDATION_SHA
    prefix=root/f'deadline_teacher_adaptation/{NAME}/1000ms' if seed==42 else root/f'deadline_teacher_seed_confirmation/seed{seed}/{NAME}'
    negatives_path=root/'rejector_data/january_rejector_train.npz'
    assert runner.legacy.digest(negatives_path)=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False)
    assert record['checkpoint_sha256']==ANCHORS[seed] and config['seed']==seed
    initial=parameter_digest(model);names=READ(root/'evaluation/open_set_manifest.json')
    assert names['classes']==runner.legacy.CLASSES
    plan=dict(seed=seed,deadlines_ms=budgets,checkpoint_sha256=ANCHORS[seed],validation_sha256=VALIDATION_SHA,evaluation_sha256=MONTH_HASHES,
        new_neural_fits=0,new_scalar_temperature_fits=len(budgets)-1,new_monthly_forwards=3*(len(budgets)-1),anchor_predictions='Existing1000ms monthlypredictions reused without repeating unchanged test forwards.',
        protocol='Inclusive cumulative rawIPT cutoff before unchangedclip. Frozen1000ms-trained teacher. Separate February4000-only temperature and MSP10th-quantile threshold per shorterbudget; 1000ms retains previouscalibration. Report allbudgets without selecting by evaluation labels.',
        wait_model='min(30th storedpacketarrival,deadline); if fewerthan30storedpackets, waitfulldeadline. No flowend signal, capture, scheduling, batchqueue or inferencecost included.',
        limitations=['Observed adaptiveCESNETcohorts, singlecheckpoint trained/selectedfor1000ms. Notanindependenttest or completeonlinecapture benchmark.',
            'Negative-input exclusion compares each evaluatedinput to actual1000ms negative-traininginputs; excludedsubsets can differ acrossbudgets.',
            'Matched-retention thresholds use evaluationlabels for diagnosis only; fixed operatingthresholds are February-only.'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__,g.__file__,
            __import__('run_one_second_input').__file__,__import__('run_deadline_teacher_ensemble').__file__,__import__('run_monthly_open_set').__file__]})
    runner.atomic_json(out/'plan.json',plan)
    val=read_npz(val_path);assert len(val['y'])==4000 and np.char.startswith(val['date'],'202502').all()
    calibrations={}
    for deadline in budgets:
        x=cropped(val['X'],deadline);logits=g.scores(model,x,config,'cuda');pred=logits.argmax(1).numpy()
        if deadline==1000:
            calibration=dict(refs['202503']['calibration']);temperature=calibration['temperature']
            expected=read_npz(run/'validation_predictions.npz');assert np.array_equal(pred,expected['pred'])
            threshold=calibration['rejection_threshold']
            assert abs(float(np.quantile(g.confidence(logits,temperature),.1,method='lower'))-threshold)<2e-6
        else:
            temperature,diagnostics=g.temperature_fit(logits,val['y'])
            threshold=float(np.quantile(g.confidence(logits,temperature),.1,method='lower'))
            calibration=dict(**diagnostics,temperature=temperature,rejection_threshold=threshold)
        conf=g.confidence(logits,temperature)
        calibration.update(validation_macro_f1=runner.metrics(val['y'],pred)['macro_f1'],known_retention=float((conf>=threshold).mean()))
        calibrations[str(deadline)]=calibration
        np.savez_compressed(out/f'validation_{deadline}.npz',id=val['id'],y=val['y'],pred=pred,confidence=conf)
        print('DEADLINE_BUDGET_CALIBRATION',deadline,json.dumps(calibration),flush=True)
    runner.atomic_json(out/'calibrations.json',calibrations)
    negatives=read_npz(negatives_path);negative_keys=input_keys(crop(negatives['X'][negatives['y']<0])[0]);rows=[]
    for month,sha in MONTH_HASHES.items():
        source=root/f'evaluation/open_set_{month}.npz';assert runner.legacy.digest(source)==sha
        raw=read_npz(source);assert len(raw['id'])==len(np.unique(raw['id']))==200000 and np.char.startswith(raw['date'],month).all()
        assert not np.intersect1d(raw['id'],val['id']).size and not np.intersect1d(raw['id'],negatives['id']).size
        x1s=crop(raw['X'])[0];known=raw['y']>=0
        for deadline in budgets:
            runner.atomic_json(out/'progress.json',dict(status='running',month=month,deadline_ms=deadline,completed=len(rows)))
            data=dict(raw,X=cropped(raw['X'],deadline));c=calibrations[str(deadline)]
            if deadline==1000:
                path=prefix/month/'predictions.npz'
                assert runner.legacy.digest(path)==refs[month]['predictions_sha256']
                old=read_npz(path);assert all(np.array_equal(old[k],raw[k]) for k in ['id','y'])
                pred,conf=old['pred'],old['confidence']
            else:
                logits=g.scores(model,data['X'],config,'cuda');pred=logits.argmax(1).numpy();conf=g.confidence(logits,c['temperature'])
                path=out/f'{month}_{deadline}_predictions.npz'
                np.savez_compressed(path,id=data['id'],y=data['y'],pred=pred,confidence=conf)
            masks=dict(all=np.ones(len(known),bool),without_exact_negative_training_inputs=~np.isin(input_keys(data['X']),negative_keys))
            groups=evaluate_scores(data,pred,conf,c['rejection_threshold'],names['app_names'],masks)
            if deadline==1000:
                for name in masks:assert groups[name]['metrics']['natural']['macro_f1']==refs[month]['groups'][name]['metrics']['natural']['macro_f1']
            wait=waiting(raw['X'],deadline);changed=np.any(data['X']!=x1s,axis=(1,2))
            row=dict(seed=seed,month=month,deadline_ms=deadline,data_sha256=sha,groups=groups,
                input_changed_vs1000ms_known=float(changed[known].mean()),wait_known_ms=dict(mean=float(wait[known].mean()),p50=float(np.median(wait[known])),p95=float(np.quantile(wait[known],.95))),
                predictions_path=str(path.relative_to(root)),predictions_sha256=runner.legacy.digest(path))
            rows.append(row);runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,calibrations=calibrations,rows=rows))
            a=groups['all'];print('DEADLINE_BUDGET_RESULT',json.dumps(dict(month=month,deadline_ms=deadline,f1=a['metrics']['natural']['macro_f1'],
                named_far90=a['matched'][2]['named_false_accept'],known_retention=a['operating']['known_coverage'],changed=row['input_changed_vs1000ms_known'],wait=row['wait_known_ms'])),flush=True)
    assert parameter_digest(model)==initial and len(rows)==3*len(budgets)
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,calibrations=calibrations,rows=rows,new_neural_fits=0,new_scalar_temperature_fits=len(budgets)-1,
        validation_artifacts={p.name:runner.legacy.digest(p) for p in out.glob('validation_*.npz')}))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('DEADLINE_LATENCY_BUDGET_COMPLETE',len(rows),flush=True)


def self_check():
    raw=np.zeros((2,3,30),np.int32);raw[0,0,:10]=[0,99,1,1,149,1,249,1,499,1];raw[0,1:,:10]=1
    raw[1,0,1:]=10;raw[1,1:]=1
    for deadline,count in zip(BUDGETS,[3,5,7,9]):
        x=cropped(raw,deadline);assert (x[0,1]!=0).sum()==count and np.array_equal(cropped(x,deadline),x)
        assert waiting(raw,deadline).tolist()==[deadline,min(290,deadline)]
    assert np.array_equal(cropped(raw,1000),crop(raw)[0])
    print('PASS:inclusive100/250/500/1000ms boundaries, idempotence, exact1sanchor and30packet-or-timeout waiting')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root,a.seed)
    else:p.error('--root required')
