"""Evaluate the three existing fixed C1 heads on QUIC22; no new fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_one_second_input import crop
from run_quic22_week47 import evaluate_quic22
from run_deadline_teacher_ensemble import VALIDATION_SHA, ANCHORS

READ=lambda p:json.loads(Path(p).read_text())


def main(root):
    root=root.resolve();plan=READ(root/'deadline_frozen_quic22_plan.json');out=root/'deadline_frozen_quic22'
    assert plan['status']=='planned' and plan['new_fits']==0 and len(plan['references'])==3
    source=root/'cross_period_quic22/cohort_raw.npz';assert runner.legacy.digest(source)==plan['cohort_sha256']
    manifest=READ(root/'cross_period_quic22/cohort_manifest.json')
    assert manifest['cohort_sha256']==plan['cohort_sha256'] and manifest['status']=='stage_complete'
    raw=read_npz(source);assert len(raw['id'])==len(np.unique(raw['id']))==200000 and (raw['y']>=0).sum()==100000
    assert np.char.startswith(raw['id'],'CESNET-QUIC22:').all()
    assert ((raw['date']>='20221121')&(raw['date']<='20221127')).all()
    raw['X']=crop(raw['X'])[0]
    valpath=root/'scaled_size_mixture/seed42/mix25/validation.npz';assert runner.legacy.digest(valpath)==VALIDATION_SHA
    val=read_npz(valpath);val['X']=crop(val['X'])[0]
    assert len(val['id'])==4000 and np.char.startswith(val['date'],'202502').all()
    baseline=READ(root/'cross_period_quic22/teacher_1000ms/metrics.json')
    assert baseline['checkpoint_sha256']==ANCHORS[42]
    anchor=root/'cross_period_quic22/teacher_1000ms/scores.npz';assert runner.legacy.digest(anchor)==baseline['scores_sha256']
    previous=read_npz(anchor);assert all(np.array_equal(previous[k],raw[k]) for k in ['id','y','app'])
    out.mkdir(exist_ok=False)
    plan=dict(plan,source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,g.__file__,__import__('run_one_second_input').__file__,__import__('run_quic22_week47').__file__]},
        baseline_metrics_sha256=runner.legacy.digest(root/'cross_period_quic22/teacher_1000ms/metrics.json'))
    runner.atomic_json(out/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rows=[]
    for label,ref in plan['references'].items():
        directory=root/label;assert runner.legacy.digest(directory/'summary.json')==ref['summary_sha256']
        study=READ(directory/'summary.json');assert study['status']=='stage_complete'
        assert study['record']['checkpoint_sha256']==study['artifacts']['best.pt']==ref['checkpoint_sha256']
        assert study['plan']['validation_sha256']==VALIDATION_SHA and study['plan']['classes']==manifest['policy']['classes']
        model,config,record=g.load_run(directory,directory,'cuda');model.requires_grad_(False);before=parameter_digest(model)
        assert record==study['record'] and config==study['plan']['config']
        calibration=study['calibration'];valpred=directory/'validation_predictions.npz'
        assert runner.legacy.digest(valpred)==study['artifacts']['validation_predictions.npz']
        expected=read_npz(valpred);assert all(np.array_equal(expected[k],val[k]) for k in ['id','y'])
        logits=g.scores(model,val['X'],config,'cuda')
        np.testing.assert_array_equal(logits.argmax(1).numpy(),expected['pred'])
        validation_confidence=g.confidence(logits,calibration['temperature'])
        np.testing.assert_allclose(validation_confidence,expected['confidence'],rtol=0,atol=2e-6)
        validation_error=float(np.max(np.abs(validation_confidence-expected['confidence'])))
        print('FROZEN_QUIC22_VALIDATION_REPLAY',label,'PASS',flush=True)
        logits=g.scores(model,raw['X'],config,'cuda');pred=logits.argmax(1).numpy();confidence=g.confidence(logits,calibration['temperature'])
        groups=evaluate_quic22(raw,pred,confidence,calibration['rejection_threshold'],manifest['policy']['app_codes'])
        path=out/(label+'_predictions.npz');np.savez_compressed(path,id=raw['id'],y=raw['y'],pred=pred,confidence=confidence,logits=logits.numpy())
        assert parameter_digest(model)==before
        row=dict(label=label,checkpoint_sha256=ref['checkpoint_sha256'],calibration=calibration,groups=groups,
            validation_prediction_replay_exact=True,validation_confidence_max_abs_error=validation_error,
            predictions_sha256=runner.legacy.digest(path))
        rows.append(row);runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,rows=rows,teacher_baseline=baseline))
        a=groups['all'];print('FROZEN_QUIC22_RESULT',json.dumps(dict(label=label,f1=a['metrics']['natural']['macro_f1'],fixed_named_far=a['breakdown']['named_unknown_apps']['accept_rate'],named_far90=next(x['named_false_accept'] for x in a['matched'] if x['target_known_retention']==.9))),flush=True)
        del model;torch.cuda.empty_cache()
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,teacher_baseline=baseline))
    print('FROZEN_QUIC22_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
