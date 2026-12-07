"""Matched full-prefix and 1000ms-input continuations of the selected OE teacher."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab as t
import generalization_lab as g
from run_frozen_rejector import read_npz
from run_one_second_input import crop, operating
import run_teacher_outlier_exposure as oe
from run_monthly_open_set import input_keys, summarize

READ=lambda p:json.loads(Path(p).read_text())


def training_tensors(raw, val, negative, mode, device):
    if mode not in ['full','1000ms']:raise ValueError('Unknown input mode')
    tx=raw['X'] if mode=='full' else crop(raw['X'])[0]
    nx=negative if mode=='full' else crop(negative)[0]
    as_x=lambda a:torch.from_numpy(runner.clip(a)).to(device)
    return as_x(tx),torch.from_numpy(raw['y']).to(device),as_x(crop(val['X'])[0]),torch.from_numpy(val['y']).to(device),as_x(nx)


def main(root):
    root=root.resolve();work=root/'scaled_size_mixture/seed42/mix25'
    report=root/'deadline_teacher_adaptation';report.mkdir(exist_ok=True)
    previous=READ(root/'teacher_outlier_exposure/summary.json');assert previous['status']=='stage_complete'
    prior=next(r for r in previous['rows'] if r['config']['name']=='OE_teacher_uniform01')
    checkpoint=Path(prior['run_dir'])/'best.pt'
    assert runner.legacy.digest(checkpoint)==prior['record']['checkpoint_sha256']=='a44866104cc6b4e63dff8fdb4e4e1be2db50e19e8b25b213ff73cab3eb646084'
    manifest=READ(work/'data_manifest.json');runner.legacy.CLASSES=manifest['classes']
    assert all(runner.legacy.digest(work/name)==sha for name,sha in manifest['artifacts'].items())
    negative_path=root/'rejector_data/january_rejector_train.npz'
    assert runner.legacy.digest(negative_path)=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in
        [Path(__file__),Path(oe.__file__),Path(__import__('run_one_second_input').__file__),Path(t.__file__),Path(g.__file__),
         Path(runner.__file__),Path(runner.legacy.__file__),Path(__import__('student_lab').__file__),
         Path(__import__('run_student_outlier_exposure').__file__),Path(__import__('run_monthly_open_set').__file__),
         Path(__import__('run_scaled_open_set').__file__),checkpoint,negative_path,work/'data_manifest.json',
         work/'train_seed42.npz',work/'validation.npz']}
    configs=[t.settings(dict(prior['config'],name='Deadline_teacher_'+mode,train_input=mode,
        selection_input='1000ms',continuation_checkpoint_sha256=prior['record']['checkpoint_sha256'])) for mode in ['full','1000ms']]
    assert all(c['bn_freeze'] and c['max_epochs']==20 and c['lr']==.0001 and c['batch']==256 and c['oe_weight']==.1 for c in configs)
    plan=dict(configs=configs,source_and_data_sha256=identity,initial_checkpoint=str(checkpoint),
        protocol='Botharms:20epochsAdamW1e-4,CE+0.1uniformOE,same100000Januaryknown/SIZE-mixture and10000outsideIDs,initialweights,shuffle/dropoutstreams. Onlyknownandnegativeinputcrop differs.',
        known_shuffle_seed=oe.SHUFFLE_SEED,negative_sample_seed=oe.NEGATIVE_SEED,negative_dropout_base_seed=oe.DROPOUT_SEED,
        checkpoint_selection='Botharms highest1000ms-croppedFebruaryknownmacro-F1 amongepochs1..20; CE tiebreak.',
        calibration='For eachselectedmodeland evaluationinputmode, temperatureand90%knownretention fitonlyonmatchingFebruaryvalidationinputs.',
        evaluation_hashes=oe.MONTH_HASHES,evaluation_modes=['full','1000ms'],
        exact_input_diagnostic='Remove commonJanuarynegativeinputmatches aftermatchingtheevaluationinputcrop; descriptiveonly, samecutoff.',
        limitations=['Single-seed adaptivecomparisononobservedmonths/sameCESNETnetwork; artificial50/50prevalence.',
            'Botharms inheritfullprefixOEtraining; fullvs1000ms continuation is notfrom-scratchcomparison.',
            'Inputmode includesbothknownandnegativecropping; doesnotisolateeach.',
            'Outsidecategories exposed; notgloballyunseenappstest. No onlinecapture/latencymeasurement.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    raw,val,*_=runner.training_data(work,42,5000,'cpu')
    negatives=read_npz(negative_path);outside=negatives['y']<0;negative=negatives['X'][outside]
    assert len(raw['y'])==100000 and len(val['y'])==4000 and len(negative)==10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negatives['date'][outside],'202501').all()
    assert not np.intersect1d(raw['id'],val['id']).size
    assert all(not np.intersect1d(negatives['id'][outside],a['id']).size for a in [raw,val])
    input_summary={k:dict(rows=len(a),changed_rows=int(crop(a)[1].sum())) for k,a in
        [('known_training',raw['X']),('outside_training',negative),('validation',val['X'])]}
    runner.atomic_json(report/'inputs.json',input_summary)
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];datasets={};masks={}
    development_ids=np.concatenate([raw['id'],val['id'],negatives['id'][outside]])
    for month,sha in oe.MONTH_HASHES.items():
        source=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(source)==sha
        data=read_npz(source);assert len(data['id'])==len(np.unique(data['id']))==200000
        assert np.char.startswith(data['date'],month).all() and not np.intersect1d(data['id'],development_ids).size
        for mode in plan['evaluation_modes']:
            x=data['X'] if mode=='full' else crop(data['X'])[0]
            nx=negative if mode=='full' else crop(negative)[0]
            datasets[(month,mode)]=dict(data,X=x)
            masks[(month,mode)]={'all':np.ones(len(x),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(x),input_keys(nx))}
    initial=torch.load(checkpoint,weights_only=True,map_location='cpu');rows=[];training=[];initial_hash=None
    for config in configs:
        runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed_models=len(training)))
        tensors=training_tensors(raw,val,negative,config['train_input'],'cuda')
        record=oe.train(work,config,initial,tensors,identity);del tensors
        record['selection']=plan['checkpoint_selection']
        out=runner.output_dir(work,config);runner.atomic_json(out/'metrics.json',record)
        initial_hash=record['initial_sha256'] if initial_hash is None else initial_hash
        assert record['initial_sha256']==initial_hash
        model,loaded,_=g.load_run(work,out,'cuda');assert loaded==config
        calibrations={};february={}
        for mode in plan['evaluation_modes']:
            vx=val['X'] if mode=='full' else crop(val['X'])[0]
            vs=g.scores(model,vx,config,'cuda');temperature,cal=g.temperature_fit(vs,val['y']);vc=g.confidence(vs,temperature)
            cal.update(temperature=temperature,rejection_threshold=float(np.quantile(vc,.1,method='lower')),
                target_known_coverage=.9,fit_split='OriginalFebruaryknownvalidation withinputmode '+mode)
            calibrations[mode]=cal
            february[mode]={'baseline':runner.metrics(val['y'],vs.argmax(1).numpy())}
            february[mode].update({variant:runner.metrics(val['y'],g.scores(model,vx,config,'cuda',variant).argmax(1).numpy()) for variant in ['size0.95','size1.05']})
            if mode=='1000ms':assert february[mode]['baseline']['macro_f1']==record['val']['macro_f1']
            for month,sha in oe.MONTH_HASHES.items():
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month,input=mode),completed_evaluations=len(rows)))
                data=datasets[(month,mode)];folder=report/config['name']/mode/month;folder.mkdir(parents=True,exist_ok=True)
                mp,pp=folder/'metrics.json',folder/'predictions.npz'
                if mp.exists():
                    row=READ(mp);assert runner.legacy.digest(pp)==row['predictions_sha256'];rows.append(row);continue
                scores=g.scores(model,data['X'],config,'cuda');pred=scores.argmax(1).numpy();conf=g.confidence(scores,temperature)
                np.savez_compressed(pp,id=data['id'],y=data['y'],pred=pred.astype(np.int16),confidence=conf)
                row=dict(label=config['name'],input_mode=mode,month=month,data_sha256=sha,
                    checkpoint_sha256=record['checkpoint_sha256'],calibration=cal,predictions_sha256=runner.legacy.digest(pp),
                    groups={name:summarize(data,pred,conf,cal['rejection_threshold'],names,mask) for name,mask in masks[(month,mode)].items()})
                runner.atomic_json(mp,row);rows.append(row);a=row['groups']['all']
                print('DEADLINE_MONTH',json.dumps(dict(label=config['name'],input=mode,month=month,known_f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
        training.append(dict(config=config,record=record,run_dir=str(out),calibrations=calibrations,february=february))
        runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,inputs=input_summary,training=training,rows=rows))
        del model;torch.cuda.empty_cache()
    assert len(training)==2 and len(rows)==12 and runner.legacy.digest(checkpoint)==prior['record']['checkpoint_sha256']
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,inputs=input_summary,training=training,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed_models=2,completed_evaluations=12))
    print('DEADLINE_COMPLETE',2,12,flush=True)


def self_check():
    # Catches cropping the control, failing to crop negatives, or using full validation.
    x=np.zeros((2,3,30),np.int32)
    x[:,0,:3]=[0,1000,1];x[:,1,:3]=[1,-1,1];x[:,2,:3]=[80,160,240]
    raw=dict(X=x,y=np.array([0,1]));val=dict(X=x.copy(),y=np.array([1,0]));original=x.copy()
    full=training_tensors(raw,val,x,'full','cpu');cut=training_tensors(raw,val,x,'1000ms','cpu')
    assert full[0][0,1,:3].tolist()==[1,-1,1]
    assert cut[0][0,1,:3].tolist()==[1,-1,0] and cut[4][0,1,:3].tolist()==[1,-1,0]
    assert full[4][0,1,:3].tolist()==[1,-1,1]
    assert full[2][0,1,:3].tolist()==cut[2][0,1,:3].tolist()==[1,-1,0]
    assert full[1].tolist()==cut[1].tolist()==[0,1] and full[3].tolist()==[1,0]
    assert np.array_equal(x,original)
    try:training_tensors(raw,val,x,'typo','cpu')
    except ValueError:pass
    else:raise AssertionError('Unknown input mode accepted')
    print('PASS: matchedIDs/labels, commoncroppedvalidation, pairedknownandnegativeinputs, inclusive1000ms, no mutation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
