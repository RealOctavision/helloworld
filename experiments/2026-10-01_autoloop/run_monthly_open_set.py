"""Eight frozen models in April/May, with unchanged February calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
import student_width4
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app

READ = lambda p: json.loads(Path(p).read_text())
LABELS = ['teacher_clean','teacher_mix25','student_width2_kd_mix25','student_width4_kd_mix25',
          'OE_width4_control','OE_width4_uniform01','OE_composition_background5000','OE_composition_balanced5000']
HASHES = {'202504':'7bd5d913edf14d36706c0d97e8c72ea911ee6aa4913613a03dc6dd198b93f448',
          '202505':'9f7001ca5308429def7c4663c3ac59b594154f0c27d0fb9ad1fff1c7b73160ae'}


def candidates(root):
    selected=[]
    for row in READ(root/'scaled_open_set/summary.json')['rows']:
        if row['candidate']['label'] in LABELS:
            selected.append(dict(row['candidate'],calibration=row['calibration']))
    for name in ['student_outlier_exposure','outlier_data_composition']:
        study=READ(root/name/'summary.json');assert study['status']=='stage_complete'
        for row in study['rows']:
            selected.append(dict(label=row['config']['name'],work=str(root/'expanded'),run_dir=row['run_dir'],
                config=row['config'],checkpoint_sha256=row['record']['checkpoint_sha256'],calibration=row['calibration']))
    assert [c['label'] for c in selected]==LABELS
    assert all(c['config']['seed']==42 and c['config']['budget']==5000 for c in selected)
    return selected


def input_keys(raw):
    x=np.ascontiguousarray(runner.clip(raw).reshape(len(raw),-1))
    return x.view(np.dtype((np.void,x.shape[1]*x.dtype.itemsize))).reshape(-1)


def summarize(data, pred, confidence, threshold, names, mask):
    y=data['y'][mask];pred=pred[mask];confidence=confidence[mask]
    return dict(rows=int(mask.sum()),metrics=g.known_metrics(y,pred),
        operating=g.rejection_curve(y,pred,confidence,[threshold])[0],
        breakdown=acceptance_by_app(data['app'][mask],y,confidence,threshold,names))


def main(root):
    root=root.resolve();report=root/'monthly_open_set';report.mkdir(exist_ok=True)
    selected=candidates(root)
    plan=dict(candidates=selected,cohort_sha256=HASHES,
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in
            [__file__,g.__file__,runner.__file__,student_width4.__file__,__import__('run_scaled_open_set').__file__]},
        protocol='No training, calibration fitting, threshold tuning, or model selection; originalFebruary2025 temperature/90%known-retentionthreshold reused.',
        exact_input_diagnostic='Common frozenJanuary10000negative-candidate pool for all8models; clipping/padding match modelinput. Thresholds unchanged after excluding matches.',
        limitations=['Seed42 only; sharedCESNETnetwork and artificial50/50prevalence.',
            'KnownApril/Maypopulations already observed; outside cohorts new for these models. Adaptive research, not finalindependenttest.',
            'Outside-head categories may be exposed in pretraining/OE. Exactinput exclusion doesnotremove near-duplicates/categoryexposure.'])
    if (report/'plan.json').exists(): assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    negative_path=root/'rejector_data/january_rejector_train.npz'
    assert runner.legacy.digest(negative_path)=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    negatives=read_npz(negative_path);negative_keys=input_keys(negatives['X'][negatives['y']<0])
    rows=[]
    with student_width4.enabled():
        for month, expected in HASHES.items():
            path=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(path)==expected
            manifest=READ(path.with_suffix('.json'));data=read_npz(path)
            assert np.char.startswith(data['date'],month).all() and len(data['y'])==200000
            assert not np.intersect1d(data['id'],negatives['id']).size
            assert (np.bincount(data['y'][data['y']>=0],minlength=20)>0).all()
            matches=np.isin(input_keys(data['X']),negative_keys)
            np.savez_compressed(report/f'input_matches_{month}.npz',id=data['id'],matches_negative_train_input=matches)
            masks={'all':np.ones(len(matches),dtype=bool),'without_exact_negative_training_inputs':~matches}
            for c in selected:
                target=report/month/c['label'];target.mkdir(parents=True,exist_ok=True)
                result_path=target/'metrics.json';pred_path=target/'predictions.npz'
                if result_path.exists():
                    row=READ(result_path)
                    assert runner.legacy.digest(pred_path)==row['predictions_sha256']
                    rows.append(row);continue
                runner.atomic_json(report/'progress.json',dict(status='running',current=dict(month=month,label=c['label']),completed=len(rows)))
                model,config,record=g.load_run(Path(c['work']),Path(c['run_dir']),'cuda')
                assert record['checkpoint_sha256']==c['checkpoint_sha256'] and config==c['config']
                assert runner.legacy.CLASSES==manifest['classes']
                logits=g.scores(model,data['X'],config,'cuda');prediction=logits.argmax(1).numpy()
                confidence=g.confidence(logits,c['calibration']['temperature']);threshold=c['calibration']['rejection_threshold']
                np.savez_compressed(pred_path,id=data['id'],y=data['y'],pred=prediction,confidence=confidence)
                row=dict(month=month,label=c['label'],checkpoint_sha256=c['checkpoint_sha256'],calibration=c['calibration'],
                    groups={name:summarize(data,prediction,confidence,threshold,manifest['app_names'],mask) for name,mask in masks.items()},
                    predictions_sha256=runner.legacy.digest(pred_path),data_sha256=expected)
                runner.atomic_json(result_path,row);rows.append(row)
                runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,rows=rows))
                a=row['groups']['all']
                print('MONTHLY_OPEN_SET_RESULT',json.dumps(dict(month=month,label=c['label'],known_f1=a['metrics']['natural']['macro_f1'],
                    operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
                del model,logits;torch.cuda.empty_cache()
    assert len(rows)==16
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('MONTHLY_OPEN_SET_COMPLETE',len(rows),flush=True)


def self_check():
    chosen=candidates(Path(__file__).parent/'current_runtime_results');assert len(chosen)==8
    raw=np.zeros((3,3,30),dtype=np.int32);raw[:,1,:2]=[1,-1];raw[:,2,:2]=100;raw[1,2,0]=101
    assert np.array_equal(np.isin(input_keys(raw),input_keys(raw[:1])),[True,False,True])
    data=dict(app=np.array([1,0,9]),y=np.array([0,-1,-1]));runner.legacy.CLASSES=[str(i) for i in range(20)]
    r=summarize(data,np.array([0,1,1]),np.array([.9,.4,.7]),.5,{'0':'background','9':'outside'},np.ones(3,dtype=bool))
    assert r['operating']['known_coverage']==1 and r['operating']['unknown_false_accept']==.5
    assert r['breakdown']['background']['accept_rate']==0 and r['breakdown']['named_unknown_apps']['accept_rate']==1
    print('PASS:8existingcandidates/calibrations, exactmodelinputmask, fixedthreshold denominators')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
