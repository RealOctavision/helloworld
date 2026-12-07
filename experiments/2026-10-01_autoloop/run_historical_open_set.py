"""CPU evaluation of five frozen models on the predeclared October cohort."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import runner
import generalization_lab as g
import student_width4
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys,summarize
from run_scaled_size_mixture import mixture

READ=lambda p:json.loads(Path(p).read_text())


def main():
    root=Path(__file__).resolve().parent;local=root/'current_runtime_results';report=root/'historical_open_set'
    prepared=READ(report/'plan.json');manifest=READ(report/'cohort_manifest.json');source=report/'cohort.npz'
    assert runner.legacy.digest(source)==manifest['npz_sha256']
    data=read_npz(source);data['X']=crop(data['X'])[0]
    validation_path=root/'data/validation.npz';validation_sha=runner.legacy.digest(validation_path)
    val=read_npz(validation_path)
    assert len(data['id'])==len(np.unique(data['id']))==200000 and np.char.startswith(data['date'],'202410').all()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    chunks=[];development_ids=[]
    for item in prepared['exclusions']:
        path=root/item['path'];assert runner.legacy.digest(path)==item['sha256']
        raw=read_npz(path);development_ids.append(raw['id']);chunks.append(input_keys(crop(raw['X'])[0]))
        if item['path']=='data/train_seed42.npz':
            augmented,selected=mixture(raw);assert selected.sum()==25000
            chunks.append(input_keys(crop(augmented['X'])[0]))
    assert not np.intersect1d(data['id'],np.concatenate(development_ids)).size
    keys=np.unique(np.concatenate(chunks));del chunks,raw
    matches=np.isin(input_keys(data['X']),keys);del keys
    masks={'all':np.ones(len(matches),bool),'without_exact_development_inputs':~matches}
    mask_path=report/'input_matches.npz'
    if mask_path.exists():
        cached=read_npz(mask_path);assert np.array_equal(cached['id'],data['id']) and np.array_equal(cached['matches'],matches)
    else:np.savez_compressed(mask_path,id=data['id'],matches=matches)
    paths=[Path(__file__),Path(runner.__file__),Path(g.__file__),Path(runner.legacy.__file__),
        Path(student_width4.__file__),Path(__import__('run_one_second_input').__file__),
        Path(__import__('run_monthly_open_set').__file__),Path(__import__('run_scaled_size_mixture').__file__),
        Path(__import__('run_size_augmentation').__file__)]
    plan=dict(preparation=prepared,cohort_sha256=manifest['npz_sha256'],mask_sha256=runner.legacy.digest(mask_path),
        matched_development_inputs=int(matches.sum()),matched_known=int(matches[data['y']>=0].sum()),matched_outside=int(matches[data['y']<0].sum()),
        source_sha256={p.name:runner.legacy.digest(p) for p in paths},validation_source_sha256=validation_sha,
        torch_version=torch.__version__,device='cpu',threads=1,inference_batch=8,
        protocol='No fitting; fivepredeclaredseed42checkpoints,1000msinput, frozenFebruarytemperatureandthreshold.',
        exact_input_scope='Cropped/clipped rawinputsfromlisteddevelopmentartifacts plusseed42teacherSIZE25%mixture; excludesexactmatches only, notnearduplicatesorallsyntheticvariants.')
    pp=report/'evaluation_plan.json'
    if pp.exists():assert READ(pp)==plan
    else:runner.atomic_json(pp,plan)
    rows=[]
    with student_width4.enabled():
        for candidate in prepared['candidates']:
            name=candidate['name'];folder=report/name;folder.mkdir(exist_ok=True)
            mp=folder/'metrics.json';pred_path=folder/'predictions.npz'
            if mp.exists():
                row=READ(mp);assert row['checkpoint_sha256']==candidate['checkpoint_sha256'] and runner.legacy.digest(pred_path)==row['predictions_sha256']
            else:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=name,completed=len(rows)))
                run=local/Path(candidate['run_dir']).relative_to('/content/quic_autoloop_20261001');work=run.parents[2]
                model,config,record=g.load_run(work,run,'cpu');assert record['checkpoint_sha256']==candidate['checkpoint_sha256']
                assert runner.legacy.CLASSES==manifest['classes']
                work_manifest=READ(work/'data_manifest.json')
                assert validation_sha==work_manifest.get('original_source_artifacts',work_manifest['artifacts'])['validation.npz']
                expected=read_npz(run/'validation_predictions.npz')
                assert np.array_equal(val['y'],expected['y'])
                validation_x=crop(val['X'])[0]
                if not rows:
                    small=g.scores(model,validation_x[:128],config,'cpu',batch=8)
                    large=g.scores(model,validation_x[:128],config,'cpu',batch=64)
                    torch.testing.assert_close(small,large,atol=1e-5,rtol=1e-4)
                    assert torch.equal(small.argmax(1),large.argmax(1))
                validation_prediction=g.scores(model,validation_x,config,'cpu',batch=8).argmax(1).numpy()
                agreement=float(np.mean(validation_prediction==expected['pred']))
                assert agreement>=.999,'Unexpected CPU/reference prediction disagreement'
                started=time.monotonic();scores=g.scores(model,data['X'],config,'cpu',batch=8);seconds=time.monotonic()-started
                pred=scores.argmax(1).numpy();cal=candidate['calibration'];conf=g.confidence(scores,cal['temperature'])
                assert np.isfinite(conf).all() and ((conf>=0)&(conf<=1)).all()
                np.savez_compressed(pred_path,id=data['id'],y=data['y'],pred=pred.astype(np.int16),confidence=conf)
                row=dict(label=name,month='202410',input_mode='1000ms',checkpoint_sha256=candidate['checkpoint_sha256'],
                    cohort_sha256=manifest['npz_sha256'],calibration=cal,cpu_validation_argmax_agreement=agreement,
                    batch_inference_seconds=seconds,predictions_sha256=runner.legacy.digest(pred_path),
                    groups={n:summarize(data,pred,conf,cal['rejection_threshold'],manifest['app_names'],m) for n,m in masks.items()})
                runner.atomic_json(mp,row);del model,scores
            rows.append(row);runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,rows=rows))
            a=row['groups']['all'];print('HISTORICAL_RESULT',json.dumps(dict(label=name,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'],cpu_validation_agreement=row['cpu_validation_argmax_agreement'])),flush=True)
    assert len(rows)==5
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=5))
    print('HISTORICAL_STAGE_COMPLETE',5,flush=True)


if __name__=='__main__':main()
