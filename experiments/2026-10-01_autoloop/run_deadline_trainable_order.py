"""Paired sampling-order confirmation of trainable lookup tables and MSP/entropy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import student_trainable_encoding as trainable
import generalization_lab as g
import run_student_outlier_exposure as oe
import run_deadline_encoding_order as order
from run_deadline_encoding_order import ROLES,VARIANTS,ORDER_PAIRS
import run_deadline_score_probe as scoring
from run_deadline_student_distillation import READ
from run_deadline_teacher_ensemble import evaluate_scores,EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def main(root):
    root=root.resolve();report=root/'deadline_trainable_order';report.mkdir(exist_ok=True)
    studies={role:READ(root/study/'summary.json') for role,study in ROLES.items()}
    assert all(d['status']=='stage_complete' for d in studies.values())
    assert runner.legacy.digest(oe.__file__)=='a81284646cadc1aed39534f10e32cbe16a594d127e055c899be117c024dbe23f'
    references={role:d['rows'][0] for role,d in studies.items()}
    reference_path=root/'trainable_order_references.json';control_refs=READ(reference_path)
    assert control_refs['status']=='verified_local_reference' and len(control_refs['frozen_controls'])==4
    for rel,sha in control_refs['source_sha256'].items():assert runner.legacy.digest(root/rel)==sha,rel
    base_study=READ(root/'deadline_trainable_encoding/summary.json')
    assert base_study['status']=='stage_complete'
    base_rows={r['role']:r for r in base_study['rows']}

    initial_path=Path(studies['clean']['plan']['initial_checkpoint'])
    assert all(r['config']['continuation_checkpoint_sha256']==runner.legacy.digest(initial_path) for r in references.values())
    member=studies['clean']['plan']['teacher'];teacher_run=Path(member['run_dir'])
    assert all(d['plan']['teacher']==member for d in studies.values())
    assert runner.legacy.digest(teacher_run/'best.pt')==member['checkpoint_sha256']
    paths=[Path(__file__),reference_path,root/'deadline_trainable_encoding/summary.json',Path(scoring.__file__),Path(oe.__file__),Path(s.__file__),Path(s.teacher_lab.__file__),Path(g.__file__),
        Path(runner.__file__),Path(runner.legacy.__file__),Path(student_width4.__file__),Path(encoding.__file__),Path(trainable.__file__),Path(__import__('run_deadline_encoding_order').__file__),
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
    assert inputs==control_refs['inputs']==base_study['plan']['inputs']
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
    with trainable.enabled():
        for repeat,(known_seed,outside_seed) in enumerate(ORDER_PAIRS,1):
            for role in (['clean','joint'] if repeat==1 else ['joint','clean']):
                control=next(r for r in control_refs['frozen_controls'] if (r['repeat'],r['role'])==(repeat,role))
                config=s.settings(dict(control['config'],name=f'Deadline_trainable_order{repeat}_{role}',
                    input_encoding='trainable_teacher',trainable_encoding_sha256=trainable.source_sha256(),
                    continuation_driver_sha256=runner.legacy.digest(__file__)))
                assert [config['known_shuffle_seed'],config['outside_draw_seed']]==[known_seed,outside_seed]
                configs.append(dict(repeat=repeat,role=role,config=config))
    plan=dict(configs=configs,inputs=inputs,source_and_data_sha256=identity,teacher=member,initial_checkpoint=str(initial_path),
        references={role:dict(run_dir=r['run_dir'],checkpoint_sha256=r['record']['checkpoint_sha256']) for role,r in references.items()},
        evaluation_inputs=evaluation_inputs,variants=VARIANTS,new_fits=4,epochs_per_fit=20,new_evaluations=40,score_evaluations=80,
        sampling_orders=ORDER_PAIRS,original_order=[20261009,20261010],frozen_controls=control_refs,
        protocol='Matched existing frozen clean/jointSIZE25 controls in twoadditional samplingorders. Sameinitialweights,data,augmentation,teacherlogits,optimizer,objective,20epochs. Onlyunfreeze32020SIZE/IPTembedding weights; fixedIPTbins. Reuse unchanged order trainer; firstepochreplay against completed original-order trainable model.',
        parameters=dict(total=355112,trainable_before=323092,trainable_after=355112),
        checkpoint_selection=studies['clean']['plan']['checkpoint_selection'],
        calibration='Eachfit cleanFebruaryvalidation temperature/90%knownretentionthreshold fixed across allvariants/months.',
        cpu='Same inference graph and parameter count; no new timing claim.',
        limitations=['Twoadditional samplingorders plus existing originalorder; sameinitialweights/data, notthree independenttrainingseeds.',
            'Adaptive previouslyobserved CESNET months and syntheticSIZE stress; noindependentnetwork evidence.',
            'Outsideapps exposed duringOE/pretraining. Filtered masks reuseoriginalnegativepatterns, notallsyntheticpatterns.',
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
    print('TRAINABLE_ORDER_INPUTS_MATCHED',json.dumps(row_identity),flush=True)
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];rows=[]
    agreements={}
    with trainable.enabled():
        for item in configs[:2]:
            role=item['role'];vx=prepared[role]['tensors'][2];tx=prepared[role]['tensors'][0]
            old=s.make_model(references[role]['config']).cuda();old.load_state_dict(initial,strict=True)
            new=s.make_model(item['config']).cuda();new.load_state_dict(initial,strict=True)
            assert s.parameter_digest(new)==s.parameter_digest(old)==references[role]['record']['initial_sha256']
            assert sum(p.numel() for p in new.parameters() if p.requires_grad)==355112
            assert sum(p.numel() for p in old.parameters() if p.requires_grad)==323092
            for x in [vx,tx[:128]]:assert torch.equal(runner.logits(old,x),runner.logits(new,x))
            agreements[role]=dict(validation_rows=4000,train_probe_rows=128,exact_logits=True,initial_sha256=s.parameter_digest(new))
            del old,new
        runner.atomic_json(report/'initial_agreement.json',agreements)
        print('TRAINABLE_ORDER_INITIAL_AGREEMENT',json.dumps(agreements),flush=True)
        replay_config=s.settings(dict(base_rows['clean']['config'],name='Deadline_trainable_order_replay',known_shuffle_seed=20261009,outside_draw_seed=20261010))
        with (Path(base_rows['clean']['run_dir'])/'history.csv').open() as stream:expected={k:float(v) for k,v in next(csv.DictReader(stream)).items()}
        replay_path=report/'control_replay.json'
        if replay_path.exists():
            replay=READ(replay_path);assert replay['expected']==expected and replay['driver_sha256']==runner.legacy.digest(__file__)
        else:
            data=prepared['clean'];replay=order.train(works['clean'],replay_config,initial,data['tensors'],data['targets'],identity,expected)
            assert replay['initial_sha256']==base_rows['clean']['record']['initial_sha256']
            replay['driver_sha256']=runner.legacy.digest(__file__);runner.atomic_json(replay_path,replay)
        print('TRAINABLE_ORDER_REPLAY_MATCHED',json.dumps(replay),flush=True)
        for item in configs:
            config=item['config'];role=item['role'];work=works[role];data=prepared[role]
            runner.atomic_json(report/'progress.json',dict(status='training',current=item,completed_fits=len(rows)))
            record=order.train(work,config,initial,data['tensors'],data['targets'],identity)
            assert record['initial_sha256']==references[role]['record']['initial_sha256'] and record['inference_parameters']==355112
            out=runner.output_dir(work,config);stored=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            assert torch.equal(stored['ipt_bins'],frozen_encoding['ipt_bins'])
            changes={k:dict(changed_elements=int((stored[k]!=frozen_encoding[k]).sum()),
                max_abs_delta=float((stored[k]-frozen_encoding[k]).abs().max())) for k in ['size_embedding.weight','ipt_embedding.weight']}
            assert all(v['changed_elements']>0 for v in changes.values());del stored
            runner.atomic_json(out/'embedding_changes.json',changes)
            inference_model,inference_config,_=g.load_run(work,out,'cuda');inference_model.requires_grad_(False)
            before=s.parameter_digest(inference_model)
            validation=read_npz(work/'validation.npz');validation_logits=g.scores(inference_model,validation['X'],inference_config,'cuda')
            assert np.array_equal(validation_logits.argmax(1).numpy(),read_npz(out/'validation_predictions.npz')['pred'])
            months={};calibration=None;entropy_calibration=None
            for month,variants in VARIANTS.items():
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(**item,month=month),completed_fits=len(rows)))
                path=Path(evaluation_inputs[month]['path']);evaluation=read_npz(path)
                assert not np.intersect1d(evaluation['id'],data['negative_ids']).size
                results=g.evaluate(work,out,path,variants=variants,save_predictions=True)
                directory=out/'generalization'/path.stem;cal=READ(directory/'calibration.json')
                if calibration is None:
                    calibration=cal;val_scores=scoring.ranking_scores(validation_logits,cal['temperature'])
                    assert float(np.quantile(val_scores['msp'][validation['y']>=0],.1,method='lower'))==cal['rejection_threshold']
                    entropy_calibration=dict(temperature=cal['temperature'],threshold=float(np.quantile(val_scores['entropy'][validation['y']>=0],.1,method='lower')),fit_split='Original February validation only')
                    val_path=out/'validation_scores.npz';np.savez_compressed(val_path,id=validation['id'],y=validation['y'],pred=validation_logits.argmax(1).numpy(),msp=val_scores['msp'],entropy=val_scores['entropy'])
                    entropy_calibration['validation_scores_sha256']=runner.legacy.digest(val_path)
                    runner.atomic_json(out/'entropy_calibration.json',entropy_calibration)
                else:assert cal==calibration
                masks={'all':np.ones(len(evaluation['y']),bool),'without_original_exact_negative_training_inputs':~np.isin(input_keys(evaluation['X']),negative_keys)}
                if month=='202410':masks['without_prior_exact_development_inputs']=~np.isin(evaluation['id'],exclusions['matched_ids'])
                groups={};score_groups={};score_files={}
                for variant in variants:
                    pred=read_npz(directory/f'{variant}_predictions.npz')
                    assert all(np.array_equal(pred[k],evaluation[k]) for k in ['id','y'])
                    groups[variant]=evaluate_scores(evaluation,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                    logits=g.scores(inference_model,evaluation['X'],inference_config,'cuda',variant)
                    values=scoring.ranking_scores(logits,cal['temperature'])
                    assert np.array_equal(logits.argmax(1).numpy(),pred['pred']) and np.array_equal(values['msp'],pred['confidence'])
                    entropy_groups=evaluate_scores(evaluation,pred['pred'],values['entropy'],entropy_calibration['threshold'],names,masks)
                    assert all(entropy_groups[k]['metrics']==groups[variant][k]['metrics'] for k in masks)
                    score_groups[variant]=dict(msp=groups[variant],entropy=entropy_groups)
                    score_path=directory/f'{variant}_scores.npz'
                    np.savez_compressed(score_path,id=evaluation['id'],y=evaluation['y'],pred=pred['pred'],msp=values['msp'],entropy=values['entropy'])
                    score_files[variant]=dict(path=str(score_path),sha256=runner.legacy.digest(score_path),msp_arrays_exact=True,class_metrics_unchanged=True)
                    a=groups[variant]['all'];print('TRAINABLE_ORDER_RESULT',json.dumps(dict(repeat=item['repeat'],role=role,month=month,variant=variant,
                        f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
                months[month]=dict(results=results,groups=groups,score_groups=score_groups,score_files=score_files)
            assert s.parameter_digest(inference_model)==before and runner.legacy.digest(out/'best.pt')==record['checkpoint_sha256']
            del inference_model;torch.cuda.empty_cache()
            rows.append(dict(**item,record=record,run_dir=str(out),calibration=calibration,entropy_calibration=entropy_calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_metadata,initial_agreement=agreements,control_replay=replay,rows=rows))
            print('TRAINABLE_ORDER_FIT_COMPLETE',json.dumps(dict(role=role,completed=len(rows),checkpoint_sha256=record['checkpoint_sha256'])),flush=True)
    assert len(rows)==4
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_metadata,initial_agreement=agreements,control_replay=replay,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed_fits=4,evaluations=40,score_evaluations=80))
    print('TRAINABLE_ORDER_COMPLETE',4,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
