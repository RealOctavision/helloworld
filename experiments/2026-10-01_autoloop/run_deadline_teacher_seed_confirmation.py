"""Repeat the fixed OE -> paired deadline protocol at downstream seeds43/44."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab as t
import generalization_lab as g
import run_teacher_outlier_exposure as oe
from run_deadline_teacher_adaptation import training_tensors
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys, summarize

READ=lambda p:json.loads(Path(p).read_text())
ANCHORS={43:'d0784194a95900286272200a99ff71a707de6f23300e2db4cfda4b42b25faf28',
         44:'9bf96f6eed0984396aff5a95501f7304a07061600488a89aaacfe6311dc76604'}
NEGATIVE_SHA='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
SELECTION='Highest1000ms-croppedFebruaryknownmacro-F1 among epochs1..20; CE tiebreak.'


def preparation_config(prior):
    return t.settings(dict(prior['config'],name='OE_teacher_uniform01',lr=.0001,schedule='constant',
        max_epochs=20,patience=0,warmup_epochs=0.,oe_weight=.1,
        continuation_checkpoint_sha256=prior['checkpoint_sha256']))


def deadline_configs(prep, checkpoint_sha):
    return [t.settings(dict(prep,name='Deadline_teacher_'+mode,train_input=mode,
        selection_input='1000ms',continuation_checkpoint_sha256=checkpoint_sha)) for mode in ['full','1000ms']]


def source_identity(root, paths):
    return {str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}


def main(root, seeds):
    root=root.resolve();report=root/'deadline_teacher_seed_confirmation';report.mkdir(exist_ok=True)
    assert len(seeds)==len(set(seeds)) and set(seeds)<=set(ANCHORS)
    source_paths=[Path(__file__),Path(t.__file__),Path(g.__file__),Path(oe.__file__),Path(runner.__file__),
        Path(runner.legacy.__file__),Path(__import__('student_lab').__file__),
        Path(__import__('run_student_outlier_exposure').__file__),Path(__import__('run_deadline_teacher_adaptation').__file__),
        Path(__import__('run_one_second_input').__file__),Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('run_scaled_open_set').__file__)]
    negative_path=root/'rejector_data/january_rejector_train.npz';assert runner.legacy.digest(negative_path)==NEGATIVE_SHA
    negative_raw=read_npz(negative_path);outside=negative_raw['y']<0;negative=negative_raw['X'][outside]
    assert len(negative)==10000 and np.char.startswith(negative_raw['date'][outside],'202501').all()
    plans={}
    for seed in seeds:
        work=root/f'scaled_size_mixture/seed{seed}/mix25';summary=READ(work.parent/'summary.json')
        assert summary['status']=='stage_complete'
        prior=next(r for r in summary['rows'] if r['role']=='mix25');checkpoint=Path(prior['run_dir'])/'best.pt'
        assert prior['config']['seed']==seed and runner.legacy.digest(checkpoint)==prior['checkpoint_sha256']==ANCHORS[seed]
        manifest=READ(work/'data_manifest.json')
        assert manifest['selected_augmented_rows']==25000
        assert all(runner.legacy.digest(work/name)==sha for name,sha in manifest['artifacts'].items())
        prep=preparation_config(prior)
        assert all(prep[k]==v for k,v in dict(bn_freeze=True,bn_affine_freeze=False,freeze='none',
            lr_mult=1,l2sp=0,ldifs=0,batch=256,weight_decay=.0001,budget=5000).items())
        plans[str(seed)]=dict(prior=prior,preparation=prep,work=str(work),manifest=manifest,
            source_and_data_sha256=source_identity(root,source_paths+[checkpoint,negative_path,work/'data_manifest.json',
                work/f'train_seed{seed}.npz',work/'validation.npz']))
    plan=dict(seeds=seeds,seed_plans=plans,new_fits=3*len(seeds),monthly_evaluations=6*len(seeds),
        protocol='Eachseed:20epochfullprefixOEpreparation selectedonfullFebruary; then20epochfullprefix/1000ms pairedcontinuations bothselectedon1000msFebruary. AdamW1e-4,b256,OE0.1,frozenBNbuffers. Sameprotocolasseed42.',
        continuation_selection=SELECTION,known_shuffle_seed=oe.SHUFFLE_SEED,negative_sample_seed=oe.NEGATIVE_SEED,
        negative_dropout_base_seed=oe.DROPOUT_SEED,evaluation_hashes=oe.MONTH_HASHES,
        evaluation_input='Primary1000ms only; temperatureand90%knownretentionthreshold fiton1000msFebruaryonly.',
        limitations=['Differentdownstreaminitializationsandknowntrainingsamples; sharedpublicpretraining,negativepool,Februaryvalidationandobservedmonths.',
            'ContinuationknownshuffleandnegativeRNG fixedacrossseeds, knowndropoutusesconfigseed.',
            'Confirmsprimarydeadlinecontrast; seed42fullprefixancillaryevaluationnotrepeated.',
            'SameCESNETnetwork, exposedoutsidecategories, artificial50/50prevalence; notindependentnetworkoronlinecapturevalidation.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];datasets={};masks={}
    negative_keys=input_keys(crop(negative)[0])
    for month,sha in oe.MONTH_HASHES.items():
        path=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(path)==sha
        data=read_npz(path);assert len(data['id'])==len(np.unique(data['id']))==200000
        assert np.char.startswith(data['date'],month).all()
        x=crop(data['X'])[0];datasets[month]=dict(data,X=x)
        masks[month]={'all':np.ones(len(x),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(x),negative_keys)}
    completed=[]
    for seed in seeds:
        item=plans[str(seed)];work=Path(item['work']);runner.legacy.CLASSES=item['manifest']['classes']
        folder=report/f'seed{seed}';folder.mkdir(exist_ok=True);prep=item['preparation'];identity=item['source_and_data_sha256']
        raw,val,tx,vx,ty,vy=runner.training_data(work,seed,5000,'cuda')
        assert len(raw['y'])==100000 and len(val['y'])==4000
        assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
        assert not np.intersect1d(raw['id'],val['id']).size
        assert all(not np.intersect1d(negative_raw['id'][outside],a['id']).size for a in [raw,val])
        development=np.concatenate([raw['id'],val['id'],negative_raw['id'][outside]])
        assert all(not np.intersect1d(data['id'],development).size for data in datasets.values())
        initial_path=Path(item['prior']['run_dir'])/'best.pt'
        runner.atomic_json(report/'progress.json',dict(status='training',seed=seed,current=prep['name'],completed_seeds=completed))
        neg_tensor=torch.from_numpy(runner.clip(negative)).cuda()
        record=oe.train(work,prep,torch.load(initial_path,weights_only=True,map_location='cpu'),(tx,ty,vx,vy,neg_tensor),identity)
        del tx,vx,ty,vy,neg_tensor
        prepared=runner.output_dir(work,prep);checkpoint=prepared/'best.pt'
        runner.atomic_json(folder/'preparation.json',dict(config=prep,record=record,run_dir=str(prepared)))
        initial=torch.load(checkpoint,weights_only=True,map_location='cpu')
        paired_identity=dict(identity,**source_identity(root,[checkpoint]));training=[];rows=[];initial_hash=None
        for config in deadline_configs(prep,record['checkpoint_sha256']):
            runner.atomic_json(report/'progress.json',dict(status='training',seed=seed,current=config['name'],completed_seeds=completed))
            tensors=training_tensors(raw,val,negative,config['train_input'],'cuda')
            result=oe.train(work,config,initial,tensors,paired_identity);del tensors
            result['selection']=SELECTION;out=runner.output_dir(work,config);runner.atomic_json(out/'metrics.json',result)
            initial_hash=result['initial_sha256'] if initial_hash is None else initial_hash
            assert result['initial_sha256']==initial_hash
            model,loaded,_=g.load_run(work,out,'cuda');assert loaded==config
            validation=crop(val['X'])[0];vs=g.scores(model,validation,config,'cuda')
            temp,cal=g.temperature_fit(vs,val['y']);vc=g.confidence(vs,temp)
            cal.update(temperature=temp,rejection_threshold=float(np.quantile(vc,.1,method='lower')),
                target_known_coverage=.9,fit_split='OriginalFebruaryknownvalidation withinputmode 1000ms')
            feb={'baseline':runner.metrics(val['y'],vs.argmax(1).numpy())}
            feb.update({v:runner.metrics(val['y'],g.scores(model,validation,config,'cuda',v).argmax(1).numpy()) for v in ['size0.95','size1.05']})
            assert feb['baseline']['macro_f1']==result['val']['macro_f1']
            for month,data in datasets.items():
                runner.atomic_json(report/'progress.json',dict(status='evaluating',seed=seed,current=dict(model=config['name'],month=month),completed_seeds=completed))
                target=folder/config['name']/month;target.mkdir(parents=True,exist_ok=True);mp=target/'metrics.json';pp=target/'predictions.npz'
                if mp.exists():
                    row=READ(mp);assert runner.legacy.digest(pp)==row['predictions_sha256'] and row['checkpoint_sha256']==result['checkpoint_sha256'] and row['calibration']==cal
                else:
                    scores=g.scores(model,data['X'],config,'cuda');pred=scores.argmax(1).numpy();conf=g.confidence(scores,temp)
                    np.savez_compressed(pp,id=data['id'],y=data['y'],pred=pred.astype(np.int16),confidence=conf)
                    row=dict(seed=seed,label=config['name'],input_mode='1000ms',month=month,data_sha256=oe.MONTH_HASHES[month],
                        checkpoint_sha256=result['checkpoint_sha256'],calibration=cal,predictions_sha256=runner.legacy.digest(pp),
                        groups={name:summarize(data,pred,conf,cal['rejection_threshold'],names,mask) for name,mask in masks[month].items()})
                    runner.atomic_json(mp,row)
                rows.append(row);a=row['groups']['all']
                print('DEADLINE_SEED_MONTH',json.dumps(dict(seed=seed,label=config['name'],month=month,known_f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            training.append(dict(config=config,record=result,run_dir=str(out),calibration=cal,february=feb))
            runner.atomic_json(folder/'summary.json',dict(status='running',seed=seed,plan=plan,preparation=record,training=training,rows=rows))
            del model;torch.cuda.empty_cache()
        assert len(training)==2 and len(rows)==6 and runner.legacy.digest(initial_path)==ANCHORS[seed]
        runner.atomic_json(folder/'summary.json',dict(status='stage_complete',seed=seed,plan=plan,preparation=record,training=training,rows=rows))
        completed.append(seed);print('DEADLINE_SEED_COMPLETE',seed,flush=True)
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,seeds={str(s):READ(report/f'seed{s}/summary.json') for s in seeds}))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed_seeds=completed))
    print('DEADLINE_SEED_CONFIRMATION_COMPLETE',seeds,flush=True)


def self_check():
    # Seed42's actual executed configs are the contract, not a second copy of defaults.
    local=Path(__file__).parent/'current_runtime_results'
    reference=READ(local/'teacher_outlier_exposure/summary.json')
    prior=next(r for r in READ(local/'scaled_size_mixture/seed42/summary.json')['rows'] if r['role']=='mix25')
    expected=next(r for r in reference['rows'] if r['config']['name']=='OE_teacher_uniform01')
    prep=preparation_config(prior);assert prep==expected['config']
    pair=deadline_configs(prep,expected['record']['checkpoint_sha256'])
    actual=READ(local/'deadline_teacher_adaptation/summary.json')['training']
    assert pair==[r['config'] for r in actual]
    for seed in ANCHORS:
        p=next(r for r in READ(local/f'scaled_size_mixture/seed{seed}/summary.json')['rows'] if r['role']=='mix25')
        q=preparation_config(p);assert q['seed']==seed and q['continuation_checkpoint_sha256']==ANCHORS[seed]
        a,b=deadline_configs(q,'prospective-prepared-checkpoint')
        assert {k for k in a if a[k]!=b[k]}=={'name','train_input'}
    print('PASS: seed42 executed preparation/pair configs exactly reproduced;43/44 preserveanchors andonlypairedinput differs')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--seeds',type=int,nargs='+',choices=[43,44],default=[43,44]);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root,a.seeds)
    else:p.error('--root required')
