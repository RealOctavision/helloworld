"""Paired sampling-order sensitivity; fixed initialweights/data, two additionalorder pairs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_student_outlier_exposure import uniform_loss
from run_deadline_student_distillation import READ
from run_deadline_teacher_ensemble import evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys

ORDER_PAIRS=[[20261109,20261110],[20261209,20261210]]
ROLES={'clean':'deadline_encoding_student','joint':'deadline_encoding_joint_mix25'}
VARIANTS={'202503':['baseline','size0.95','size1.05'],'202504':['baseline','size0.95','size1.05'],'202505':['baseline','size0.95','size1.05'],'202410':['baseline']}


def order_generators(config):
    seeds=[config['known_shuffle_seed'],config['outside_draw_seed']]
    if any(type(value) is not int or not 0<=value<2**63 for value in seeds):raise ValueError('Invalid sampling-order seeds')
    return tuple(torch.Generator().manual_seed(value) for value in seeds)


def train(work, config, initial, tensors, targets, identity, expected_first_epoch=None):
    out = runner.output_dir(work, config)
    if expected_first_epoch is None: out.mkdir(parents=True, exist_ok=True)
    if expected_first_epoch is None and (out/'metrics.json').exists():
        record = json.loads((out/'metrics.json').read_text())
        assert record['status'] == 'complete' and record['config'] == config and record['source_hashes'] == identity
        assert record['checkpoint_sha256'] == runner.legacy.digest(out/'best.pt')
        return record
    assert not (out/'history.csv').exists(), 'Incomplete training requires explicit recovery, not silent restart'
    if expected_first_epoch is None: runner.atomic_json(out/'config.json', config)
    tx, ty, vx, vy, negative = tensors
    torch.manual_seed(config['seed']); model = s.make_model(config).cuda()
    model.load_state_dict(initial, strict=True); initial_hash = s.parameter_digest(model)
    initial_main_hash = s.parameter_digest(model, adapter=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    shuffle, outside_rng = order_generators(config)
    best, history, started = (-1., float('-inf')), [], time.monotonic()
    for epoch in range(1, 2 if expected_first_epoch is not None else 21):
        model.train(); known_total = outside_total = 0.
        order = torch.randperm(len(ty), generator=shuffle)
        for indexes in order.split(config['batch']):
            indexes = indexes.cuda()
            known_loss = runner.legacy.loss_fn(model(tx[indexes]), ty[indexes], targets[indexes], config['alpha'], config['tau'])
            if config['oe_weight']:
                neg_indexes = torch.randint(len(negative), (len(indexes),), generator=outside_rng).cuda()
                extra = uniform_loss(model(negative[neg_indexes]))
            else:
                extra = known_loss.new_zeros(())
            loss = known_loss + config['oe_weight']*extra
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite objective')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            known_total += float(known_loss.detach())*len(indexes)
            outside_total += float(extra.detach())*len(indexes)
        logits = runner.logits(model, vx); metrics = runner.metrics(vy.cpu().numpy(), logits.argmax(1).numpy())
        ce = float(F.cross_entropy(logits, vy.cpu())); assert math.isfinite(ce)
        key = (metrics['macro_f1'], -ce)
        entry=dict(epoch=epoch,known_kd_loss=known_total/len(ty),outside_uniform_ce=outside_total/len(ty),val_f1=key[0],val_ce=ce)
        if expected_first_epoch is not None:
            assert entry['val_f1']==expected_first_epoch['val_f1']
            for field in ['known_kd_loss','outside_uniform_ce','val_ce']:
                assert math.isclose(entry[field],expected_first_epoch[field],rel_tol=1e-6,abs_tol=1e-7),(field,entry[field],expected_first_epoch[field])
            return dict(status='first_epoch_matches_original',actual=entry,expected=expected_first_epoch,initial_sha256=initial_hash)
        history.append(entry)
        if key > best:
            best, selected_epoch = key, epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        with (out/'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
        print('OUTLIER_EPOCH', json.dumps(dict(name=config['name'], **history[-1])), flush=True)
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True, map_location='cpu'), strict=True)
    logits = runner.logits(model, vx)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    record = dict(status='complete', config=config, selected_epoch=selected_epoch, epochs_run=20,
        val=runner.metrics(vy.cpu().numpy(), logits.argmax(1).numpy()),
        initial_sha256=initial_hash, initial_main_sha256=initial_main_hash,
        checkpoint_sha256=runner.legacy.digest(out/'best.pt'), source_hashes=identity,
        inference_parameters=sum(p.numel() for p in model.parameters()), optimization_seconds=time.monotonic()-started,
        known_examples_per_epoch=len(ty), extra_negative_unique_rows=len(negative) if config['oe_weight'] else 0,
        extra_negative_draws_per_epoch=len(ty) if config['oe_weight'] else 0,
        negative_sampling='Uniform with replacement over frozen January10000 negatives; separate RNG from known shuffle',
        selection='Highest original February macro-F1 among epochs1..20; CE tie-break; no early stopping or March selection')
    np.savez_compressed(out/'validation_predictions.npz', y=vy.cpu().numpy(), pred=logits.argmax(1).numpy())
    runner.atomic_json(out/'metrics.json', record)
    print('OUTLIER_TRAIN_COMPLETE', json.dumps(dict(name=config['name'], selected_epoch=selected_epoch,
        val_f1=record['val']['macro_f1'], seconds=record['optimization_seconds'])), flush=True)
    return record


def main(root):
    root=root.resolve();report=root/'deadline_encoding_order';report.mkdir(exist_ok=True)
    studies={role:READ(root/study/'summary.json') for role,study in ROLES.items()}
    assert all(d['status']=='stage_complete' for d in studies.values())
    assert runner.legacy.digest(oe.__file__)=='a81284646cadc1aed39534f10e32cbe16a594d127e055c899be117c024dbe23f'
    references={role:d['rows'][0] for role,d in studies.items()}
    initial_path=Path(studies['clean']['plan']['initial_checkpoint'])
    assert all(r['config']['continuation_checkpoint_sha256']==runner.legacy.digest(initial_path) for r in references.values())
    member=studies['clean']['plan']['teacher'];teacher_run=Path(member['run_dir'])
    assert all(d['plan']['teacher']==member for d in studies.values())
    assert runner.legacy.digest(teacher_run/'best.pt')==member['checkpoint_sha256']
    paths=[Path(__file__),Path(oe.__file__),Path(s.__file__),Path(s.teacher_lab.__file__),Path(g.__file__),
        Path(runner.__file__),Path(runner.legacy.__file__),Path(student_width4.__file__),Path(encoding.__file__),
        Path(__import__('run_deadline_teacher_ensemble').__file__),Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__),initial_path,teacher_run/'best.pt']
    works={};inputs={}
    for role,study in ROLES.items():
        old_work=root/study/'work';work=report/'work'/role;work.mkdir(parents=True,exist_ok=True);works[role]=work
        manifest=READ(old_work/'data_manifest.json');inputs[role]={}
        for name in ['train_seed42.npz','validation.npz','january_rejector_train.npz','data_manifest.json']:
            source=old_work/name;target=work/name;sha=runner.legacy.digest(source)
            if name.endswith('.npz'):assert sha==manifest['artifacts'][name]
            if target.exists():assert runner.legacy.digest(target)==sha
            else:shutil.copyfile(source,target)
            inputs[role][name]=sha;paths.extend([source,target])
        ref_run=Path(references[role]['run_dir'])
        assert runner.legacy.digest(ref_run/'best.pt')==references[role]['record']['checkpoint_sha256']
        paths.extend([root/study/'summary.json',ref_run/'best.pt',ref_run/'history.csv'])
    assert inputs['clean']['validation.npz']==inputs['joint']['validation.npz']
    runner.legacy.CLASSES=READ(works['clean']/'data_manifest.json')['classes']
    assert runner.legacy.CLASSES==READ(works['joint']/'data_manifest.json')['classes']
    evaluation_inputs={}
    for month in VARIANTS:
        receipt=studies['clean']['plan']['evaluation_inputs'][month]
        path=root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        assert runner.legacy.digest(path)==receipt['cropped_sha256']
        evaluation_inputs[month]=dict(receipt,path=str(path))
    exclusions_path=root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path)==EXCLUSIONS_SHA
    exclusions=READ(exclusions_path);paths.append(exclusions_path)
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    for study in studies.values():
        for key,sha in identity.items():
            if key in study['plan']['source_and_data_sha256']:assert sha==study['plan']['source_and_data_sha256'][key],key
    configs=[]
    with encoding.enabled():
        for repeat,(known_seed,outside_seed) in enumerate(ORDER_PAIRS,1):
            for role in (['clean','joint'] if repeat==1 else ['joint','clean']):
                config=s.settings(dict(references[role]['config'],name=f'Deadline_encoding_order{repeat}_{role}',
                    known_shuffle_seed=known_seed,outside_draw_seed=outside_seed,continuation_driver_sha256=runner.legacy.digest(__file__)))
                configs.append(dict(repeat=repeat,role=role,config=config))
    plan=dict(configs=configs,inputs=inputs,source_and_data_sha256=identity,teacher=member,initial_checkpoint=str(initial_path),
        references={role:dict(run_dir=r['run_dir'],checkpoint_sha256=r['record']['checkpoint_sha256']) for role,r in references.items()},
        evaluation_inputs=evaluation_inputs,variants=VARIANTS,order_pairs=ORDER_PAIRS,new_fits=4,epochs_per_fit=20,new_evaluations=40,
        original_order_pair=[20261009,20261010],
        protocol='Twoadditional paired permutations/drawstreams for cleanlearned versus jointSIZE25. Same originalinitialization42, architecture, dataIDs, fixedaugmentation, teacher andhyperparameters. Botharms ineachpair use thesameknown/negative RNGseeds. This tests samplingorder only, notdifferentinitializations ordata.',
        checkpoint_selection=studies['clean']['plan']['checkpoint_selection'],
        calibration='Eachfit cleanFebruaryvalidation temperature/90%knownretentionthreshold fixed across allvariants/months.',
        cpu='Unchanged architecture; no new timing.',
        limitations=['Adaptive previouslyobserved CESNET months, syntheticSIZE stress; noindependentnetwork ornewdata evidence.',
            'Fixed initialization andaugmentation masks; onlysamplingorder varied. Threeorder repetitions are notthreefull trainingseeds.',
            'Outsideapps exposed duringOE/pretraining. Filtered masks reuseoriginalnegativepatterns, notallnewsyntheticpatterns.',
            'Matchedretention thresholds are diagnostic, notdeployable thresholds chosen fromevaluationlabels.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    teacher,_,_=g.load_run(teacher_run.parents[2],teacher_run,'cuda');teacher.requires_grad_(False)
    frozen_encoding=encoding.teacher_state(teacher)
    initial=encoding.extend_state(torch.load(initial_path,weights_only=True,map_location='cpu'),frozen_encoding)
    prepared={};target_metadata={};row_identity={}
    for role,work in works.items():
        raw,val,tx,vx,ty,vy=runner.training_data(work,42,5000,'cuda')
        negatives=read_npz(work/'january_rejector_train.npz');mask=negatives['y']<0
        assert len(raw['y'])==100000 and len(val['y'])==4000 and mask.sum()==10000
        assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
        assert all(not np.intersect1d(negatives['id'][mask],a['id']).size for a in [raw,val])
        negative=torch.from_numpy(runner.clip(negatives['X'][mask])).cuda()
        logits,_=s.teacher_targets(teacher,tx)
        meta=dict(teacher_sha256=member['checkpoint_sha256'],shape=list(logits.shape),
            logits_sha256=hashlib.sha256(logits.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
            training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),
            encoding_tensors={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in frozen_encoding.items()})
        assert meta==studies[role]['targets'];target_metadata[role]=meta
        row_identity[role]={key:hashlib.sha256(raw[key].tobytes()).hexdigest() for key in ['id','y','date']}
        row_identity[role]['negative_ids']=hashlib.sha256(negatives['id'][mask].tobytes()).hexdigest()
        prepared[role]=dict(tensors=(tx,ty,vx,vy,negative),targets=logits,negative_ids=negatives['id'][mask])
        if role=='clean':negative_keys=input_keys(negatives['X'][mask])
    assert row_identity['clean']==row_identity['joint'];del teacher
    runner.atomic_json(report/'targets.json',dict(targets=target_metadata,row_identity=row_identity))
    print('ENCODING_ORDER_INPUTS_MATCHED',json.dumps(row_identity),flush=True)
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];rows=[]
    with encoding.enabled():
        replay_config=s.settings(dict(references['clean']['config'],name='Deadline_encoding_order_replay',known_shuffle_seed=20261009,outside_draw_seed=20261010))
        replay_path=report/'control_replay.json'
        with (Path(references['clean']['run_dir'])/'history.csv').open() as stream:expected={k:float(v) for k,v in next(csv.DictReader(stream)).items()}
        if replay_path.exists():
            replay=READ(replay_path);assert replay['expected']==expected and replay['driver_sha256']==runner.legacy.digest(__file__)
        else:
            runner.atomic_json(report/'progress.json',dict(status='control_replay',completed_fits=0))
            data=prepared['clean'];replay=train(works['clean'],replay_config,initial,data['tensors'],data['targets'],identity,expected)
            assert replay['initial_sha256']==references['clean']['record']['initial_sha256']
            replay['driver_sha256']=runner.legacy.digest(__file__);runner.atomic_json(replay_path,replay)
        print('ENCODING_ORDER_REPLAY_MATCHED',json.dumps(replay),flush=True)
        for item in configs:
            config=item['config'];role=item['role'];work=works[role];data=prepared[role]
            runner.atomic_json(report/'progress.json',dict(status='training',current=item,completed_fits=len(rows)))
            record=train(work,config,initial,data['tensors'],data['targets'],identity)
            assert record['initial_sha256']==references[role]['record']['initial_sha256'] and record['inference_parameters']==355112
            out=runner.output_dir(work,config);stored=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            assert all(torch.equal(stored[k],v) for k,v in frozen_encoding.items());del stored
            months={};calibration=None
            for month,variants in VARIANTS.items():
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(**item,month=month),completed_fits=len(rows)))
                path=Path(evaluation_inputs[month]['path']);evaluation=read_npz(path)
                assert not np.intersect1d(evaluation['id'],data['negative_ids']).size
                results=g.evaluate(work,out,path,variants=variants,save_predictions=True)
                directory=out/'generalization'/path.stem;cal=READ(directory/'calibration.json')
                if calibration is None:calibration=cal
                else:assert cal==calibration
                masks={'all':np.ones(len(evaluation['y']),bool),'without_original_exact_negative_training_inputs':~np.isin(input_keys(evaluation['X']),negative_keys)}
                if month=='202410':masks['without_prior_exact_development_inputs']=~np.isin(evaluation['id'],exclusions['matched_ids'])
                groups={}
                for variant in variants:
                    pred=read_npz(directory/f'{variant}_predictions.npz')
                    assert all(np.array_equal(pred[k],evaluation[k]) for k in ['id','y'])
                    groups[variant]=evaluate_scores(evaluation,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                    a=groups[variant]['all'];print('ENCODING_ORDER_RESULT',json.dumps(dict(repeat=item['repeat'],role=role,month=month,variant=variant,
                        f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
                months[month]=dict(results=results,groups=groups)
            rows.append(dict(**item,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_metadata,control_replay=replay,rows=rows))
            print('ENCODING_ORDER_FIT_COMPLETE',json.dumps(dict(repeat=item['repeat'],role=role,completed=len(rows),checkpoint_sha256=record['checkpoint_sha256'])),flush=True)
    assert len(rows)==4
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_metadata,control_replay=replay,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed_fits=4,evaluations=40))
    print('ENCODING_ORDER_COMPLETE',4,flush=True)


def self_check():
    base=dict(known_shuffle_seed=20261009,outside_draw_seed=20261010)
    left=order_generators(base);right=order_generators(base)
    assert torch.equal(torch.randperm(1000,generator=left[0]),torch.randperm(1000,generator=right[0]))
    assert torch.equal(torch.randint(100,(1000,),generator=left[1]),torch.randint(100,(1000,),generator=right[1]))
    torch.randint(100,(1000,),generator=left[1])
    assert torch.equal(torch.randperm(1000,generator=left[0]),torch.randperm(1000,generator=right[0]))
    other=order_generators(dict(known_shuffle_seed=ORDER_PAIRS[0][0],outside_draw_seed=ORDER_PAIRS[0][1]))
    original=order_generators(base)
    assert not torch.equal(torch.randperm(1000,generator=other[0]),torch.randperm(1000,generator=original[0]))
    for value in [True,-1,2**63,1.5]:
        try:order_generators(dict(base,known_shuffle_seed=value))
        except ValueError:pass
        else:raise AssertionError('Invalid order seed accepted')
    print('PASS: paired streams identical; negatives independent ofknown shuffle; changedseed changesorder; invalidseeds rejected. A100firstepochreplay remains required.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root or --self-check required')
