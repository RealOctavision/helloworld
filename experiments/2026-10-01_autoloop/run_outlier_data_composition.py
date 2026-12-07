"""Two fixed5000-row outlier pools: background only versus half named apps."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app


def subsets(raw):
    outside = raw['y'] < 0
    background = np.flatnonzero(outside & np.isin(raw['app'], [0,51,52]))
    named = np.flatnonzero(outside & ~np.isin(raw['app'], [0,51,52]))
    if len(background) != 5000 or len(named) != 5000:
        raise ValueError('Expected frozen5000 background and5000 named-app candidates')
    mixed = np.concatenate([np.random.default_rng(20261011).choice(background,2500,replace=False),
        np.random.default_rng(20261012).choice(named,2500,replace=False)])
    assert np.array_equal(np.unique(raw['app'][mixed[2500:]]), np.unique(raw['app'][named]))
    result = dict(background5000=background, balanced5000=mixed)
    assert all(len(v) == len(np.unique(v)) == 5000 and outside[v].all() for v in result.values())
    return result


def main(root):
    root=root.resolve(); work=root/'expanded'; report=root/'outlier_data_composition';report.mkdir(exist_ok=True)
    read=lambda p:json.loads(p.read_text());digest=runner.legacy.digest
    assert digest(oe.__file__) == 'a81284646cadc1aed39534f10e32cbe16a594d127e055c899be117c024dbe23f'
    previous=read(root/'student_outlier_exposure/summary.json');assert previous['status']=='stage_complete'
    original=next(r for r in read(root/'student_capacity/seed42/summary.json')['rows'] if r['role']=='kd_mix25')
    checkpoint=Path(original['run_dir'])/'best.pt';assert digest(checkpoint)==original['checkpoint_sha256']
    negative_path=root/'rejector_data/january_rejector_train.npz';manifest=read(negative_path.with_name('data_manifest.json'))
    assert digest(negative_path)==manifest['npz_sha256']=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    raw=read_npz(negative_path);selected=subsets(raw)
    selection_path=report/'negative_selection.npz'
    if selection_path.exists():
        saved=read_npz(selection_path);assert set(saved)==set(selected) and all(np.array_equal(saved[k],v) for k,v in selected.items())
    else:
        np.savez_compressed(selection_path,**selected)
    source_paths=[Path(__file__),Path(oe.__file__),Path(s.__file__),Path(s.teacher_lab.__file__),Path(g.__file__),
        Path(runner.__file__),Path(runner.legacy.__file__),Path(student_width4.__file__),work/'train_seed42.npz',
        work/'validation.npz',negative_path,selection_path,checkpoint]
    identity={p.name:digest(p) for p in source_paths}
    data_manifest=read(work/'data_manifest.json');runner.legacy.CLASSES=data_manifest['classes']
    assert data_manifest['classes']==manifest['classes']
    assert all(identity[k]==data_manifest['artifacts'][k] for k in ['train_seed42.npz','validation.npz'])
    base=next(r['config'] for r in previous['rows'] if r['config']['oe_weight']==.1)
    configs=[dict(base,name='OE_composition_'+role,negative_subset=role,
        negative_indices_sha256=hashlib.sha256(indexes.astype('<i8').tobytes()).hexdigest(),
        continuation_driver_sha256=identity[Path(__file__).name]) for role,indexes in selected.items()]
    subset_details={role:dict(rows=len(indexes),background_rows=int(np.isin(raw['app'][indexes],[0,51,52]).sum()),
        app_counts={str(int(code)):int((raw['app'][indexes]==code).sum()) for code in np.unique(raw['app'][indexes])},
        ids_sha256=hashlib.sha256(raw['id'][indexes].astype('<i8').tobytes()).hexdigest()) for role,indexes in selected.items()}
    plan=dict(configs=configs,source_and_data_sha256=identity,subsets=subset_details,
        parent_negative_source_sha256=manifest['npz_sha256'],previous_summary_sha256=digest(root/'student_outlier_exposure/summary.json'),
        selection='Negative rows selected from January only with fixed RNG20261011/20261012; no sample selection on February/March outputs.',
        protocol='Same unique extra-label count5000,100000 known January rows,100000 negative draws per epoch,20epochs,paired initial weights/known shuffle/optimizer; composition differs.',
        checkpoint_and_threshold='Reuse preceding pilot: highest February known macro-F1 among epochs1..20, temperature and90%retention threshold on same known validation.',
        limitations=['Single-seed adaptive data-composition study; March is already observed and prevalence artificial50/50.',
            'Background-only arm excludes named outside-app labels from this additional learning stage; public pretraining may have exposed those apps.',
            'Balanced arm exposes all30 named outside-head categories. This is not globally unseen-class evaluation.',
            'Each5000-row pool is sampled with replacement during training; equal unique-label budget and negative draw count, not matched app distributions.'])
    if (report/'plan.json').exists():
        assert read(report/'plan.json')==plan
    else:
        runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    train_data,val,tx,vx,ty,vy=runner.training_data(work,42,5000,'cuda')
    eval_path=root/'evaluation/open_set_202503.npz';evaluation=read_npz(eval_path)
    assert digest(eval_path)=='69029b5d76ae117997e84a22fd20763802be5f7bd5f30421d301f8cc09545203'
    for indexes in selected.values():
        assert np.char.startswith(raw['date'][indexes],'202501').all()
        assert all(not np.intersect1d(raw['id'][indexes],other['id']).size for other in [train_data,val,evaluation])
    teacher,teacher_sha=s.load_teacher(work,base);assert teacher_sha==base['teacher_sha256']
    targets,_=s.teacher_targets(teacher.cuda(),tx);del teacher
    initial=torch.load(checkpoint,weights_only=True,map_location='cpu');rows=[]
    expected_initial=previous['rows'][0]['record']['initial_sha256']
    with student_width4.enabled():
        for config in configs:
            config=s.settings(config);role=config['negative_subset'];indexes=selected[role]
            runner.atomic_json(report/'progress.json',dict(status='training',current=role,completed=len(rows)))
            negative=torch.from_numpy(runner.clip(raw['X'][indexes])).cuda()
            record=oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets,identity)
            assert record['initial_sha256']==expected_initial and record['extra_negative_unique_rows']==5000
            out=runner.output_dir(work,config)
            # The reused pilot's descriptive string says10000; actual sampling uses len(negative).
            record['negative_sampling']='Uniform with replacement over frozen January5000-row '+role+' subset; separate RNG from known shuffle'
            runner.atomic_json(out/'metrics.json',record)
            model,_,_=g.load_run(work,out,'cuda')
            february={v:runner.metrics(val['y'],g.scores(model,val['X'],config,'cuda',v).argmax(1).numpy())
                for v in ['baseline','size0.95','size1.05']}
            assert february['baseline']['macro_f1']==record['val']['macro_f1'];del model
            evaluated=g.evaluate(work,out,eval_path,variants=['baseline'],save_predictions=True)
            directory=out/'generalization/open_set_202503';calibration=read(directory/'calibration.json')
            predictions=read_npz(directory/'baseline_predictions.npz')
            assert all(np.array_equal(predictions[k],evaluation[k]) for k in ['id','y'])
            threshold=calibration['rejection_threshold'];operating=next(x for x in evaluated['baseline']['rejection'] if x['threshold']==threshold)
            breakdown=acceptance_by_app(evaluation['app'],evaluation['y'],predictions['confidence'],threshold,manifest['app_names'])
            row=dict(config=config,record=record,run_dir=str(out),february=february,results=evaluated,calibration=calibration,
                operating=operating,breakdown=breakdown,negative_subset=role)
            rows.append(row);runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,rows=rows))
            print('COMPOSITION_RESULT',json.dumps(dict(role=role,february_f1=record['val']['macro_f1'],
                march_known_f1=evaluated['baseline']['metrics']['natural']['macro_f1'],operating=operating,
                named_unknown_accept=breakdown['named_unknown_apps']['accept_rate'])),flush=True)
            del negative
    assert digest(checkpoint)==original['checkpoint_sha256']
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('COMPOSITION_COMPLETE',2,flush=True)


def self_check():
    app=np.array([1]*100+[0]*2000+[51]*1500+[52]*1500+[9]*2500+[10]*2500)
    raw=dict(app=app,y=np.r_[np.zeros(100,dtype=int),np.full(10000,-1)])
    a,b=subsets(raw),subsets(raw)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    assert np.isin(app[a['background5000']],[0,51,52]).all()
    assert np.isin(app[a['balanced5000']],[0,51,52]).sum()==2500
    assert np.intersect1d(a['background5000'],a['balanced5000']).size==2500
    print('PASS: deterministic distinct5000-row subsets,5000/0 vs2500/2500 composition, known-row exclusion')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
