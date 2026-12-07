"""Matched SIZE-only versus IPT-only lookup training on the clean recipe."""
import argparse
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
import student_selective_encoding as selective
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_deadline_encoding_order import VARIANTS
ROLES = dict(size="deadline_encoding_student", ipt="deadline_encoding_student")
from run_deadline_student_distillation import READ
from run_deadline_teacher_ensemble import evaluate_scores,EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def main(root):
    root=root.resolve();report=root/'deadline_selective_encoding';report.mkdir(exist_ok=True)
    studies={role:READ(root/study/'summary.json') for role,study in ROLES.items()}
    assert all(d['status']=='stage_complete' for d in studies.values())
    full=READ(root/'deadline_trainable_encoding/summary.json')
    assert full['status']=='stage_complete' and len(full['rows'])==2
    full_clean=next(r for r in full['rows'] if r['role']=='clean')
    assert runner.legacy.digest(oe.__file__)=='a81284646cadc1aed39534f10e32cbe16a594d127e055c899be117c024dbe23f'
    references={role:d['rows'][0] for role,d in studies.items()}
    initial_path=Path(studies['size']['plan']['initial_checkpoint'])
    assert all(r['config']['continuation_checkpoint_sha256']==runner.legacy.digest(initial_path) for r in references.values())
    member=studies['size']['plan']['teacher'];teacher_run=Path(member['run_dir'])
    assert all(d['plan']['teacher']==member for d in studies.values())
    assert runner.legacy.digest(teacher_run/'best.pt')==member['checkpoint_sha256']
    paths=[Path(__file__),Path(oe.__file__),Path(s.__file__),Path(s.teacher_lab.__file__),Path(g.__file__),
        Path(runner.__file__),Path(runner.legacy.__file__),Path(student_width4.__file__),Path(encoding.__file__),Path(trainable.__file__),Path(selective.__file__),Path(__import__('run_deadline_encoding_order').__file__),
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
    assert inputs['size']['validation.npz']==inputs['ipt']['validation.npz']
    runner.legacy.CLASSES=READ(works['size']/'data_manifest.json')['classes']
    assert runner.legacy.CLASSES==READ(works['ipt']/'data_manifest.json')['classes']
    evaluation_inputs={}
    for month in VARIANTS:
        receipt=studies['size']['plan']['evaluation_inputs'][month]
        path=root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        assert runner.legacy.digest(path)==receipt['cropped_sha256']
        evaluation_inputs[month]=dict(receipt,path=str(path))
    exclusions_path=root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path)==EXCLUSIONS_SHA
    exclusions=READ(exclusions_path);paths.append(exclusions_path)
    paths.append(root/'deadline_trainable_encoding/summary.json')
    assert inputs['size']==full['plan']['inputs']['clean']
    assert full_clean['record']['initial_sha256']==references['size']['record']['initial_sha256']
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    for study in studies.values():
        for key,sha in identity.items():
            if key in study['plan']['source_and_data_sha256']:assert sha==study['plan']['source_and_data_sha256'][key],key
    configs=[]
    with selective.enabled():
        for role in ROLES:
            config=s.settings(dict(references[role]['config'],name=f'Deadline_selective_encoding_{role}',
                input_encoding='selective_teacher',trainable_encoding_sha256=trainable.source_sha256(),
                lookup_trainable=role,selective_encoding_sha256=selective.source_sha256(),
                continuation_driver_sha256=runner.legacy.digest(__file__)))
            configs.append(dict(role=role,config=config))
    plan=dict(configs=configs,inputs=inputs,source_and_data_sha256=identity,teacher=member,initial_checkpoint=str(initial_path),
        references={role:dict(run_dir=r['run_dir'],checkpoint_sha256=r['record']['checkpoint_sha256']) for role,r in references.items()},
        evaluation_inputs=evaluation_inputs,variants=VARIANTS,new_fits=2,epochs_per_fit=20,new_evaluations=20,
        sampling_order=[20261009,20261010],
        protocol='Matched original clean frozen and full-trainable references: same initialweights, clean data, teacher logits, optimizer, sampling, objective and20epochs. Only SIZE30020 or IPT2000 lookupweights train; otherlookup and IPTbins fixed. Reuse unchanged originalOEtrainer.',
        parameters=dict(total=355112,trainable_before=323092,trainable_after=dict(size=353112,ipt=325092)),
        checkpoint_selection=studies['size']['plan']['checkpoint_selection'],
        calibration='Eachfit cleanFebruaryvalidation temperature/90%knownretentionthreshold fixed across allvariants/months.',
        cpu='Same inference graph and parameter count; no new timing claim.',
        limitations=['Single sampling order perrecipe; notindependentseedconfirmation.',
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
        assert meta==studies[role]['targets']==full['targets']['clean'];target_metadata[role]=meta
        row_identity[role]={key:hashlib.sha256(raw[key].tobytes()).hexdigest() for key in ['id','y','date']}
        row_identity[role]['negative_ids']=hashlib.sha256(negatives['id'][mask].tobytes()).hexdigest()
        prepared[role]=dict(tensors=(tx,ty,vx,vy,negative),targets=logits,negative_ids=negatives['id'][mask])
        if role=='size':negative_keys=input_keys(negatives['X'][mask])
    assert row_identity['size']==row_identity['ipt'];del teacher
    runner.atomic_json(report/'targets.json',dict(targets=target_metadata,row_identity=row_identity))
    print('SELECTIVE_ENCODING_INPUTS_MATCHED',json.dumps(row_identity),flush=True)
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];rows=[]
    agreements={}
    with selective.enabled():
        for item in configs:
            role=item['role'];vx=prepared[role]['tensors'][2];tx=prepared[role]['tensors'][0]
            old=s.make_model(references[role]['config']).cuda();old.load_state_dict(initial,strict=True)
            new=s.make_model(item['config']).cuda();new.load_state_dict(initial,strict=True)
            assert s.parameter_digest(new)==s.parameter_digest(old)==references[role]['record']['initial_sha256']
            assert sum(p.numel() for p in new.parameters() if p.requires_grad)==dict(size=353112,ipt=325092)[role]
            assert sum(p.numel() for p in old.parameters() if p.requires_grad)==323092
            for x in [vx,tx[:128]]:assert torch.equal(runner.logits(old,x),runner.logits(new,x))
            agreements[role]=dict(validation_rows=4000,train_probe_rows=128,exact_logits=True,initial_sha256=s.parameter_digest(new))
            del old,new
        runner.atomic_json(report/'initial_agreement.json',agreements)
        print('SELECTIVE_ENCODING_INITIAL_AGREEMENT',json.dumps(agreements),flush=True)
        for item in configs:
            config=item['config'];role=item['role'];work=works[role];data=prepared[role]
            runner.atomic_json(report/'progress.json',dict(status='training',current=item,completed_fits=len(rows)))
            record=oe.train(work,config,initial,data['tensors'],data['targets'],identity)
            assert record['initial_sha256']==references[role]['record']['initial_sha256'] and record['inference_parameters']==355112
            out=runner.output_dir(work,config);stored=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            assert torch.equal(stored['ipt_bins'],frozen_encoding['ipt_bins'])
            changes={k:dict(changed_elements=int((stored[k]!=frozen_encoding[k]).sum()),
                max_abs_delta=float((stored[k]-frozen_encoding[k]).abs().max())) for k in ['size_embedding.weight','ipt_embedding.weight']}
            assert changes[role+'_embedding.weight']['changed_elements']>0
            assert changes[('ipt' if role=='size' else 'size')+'_embedding.weight']['changed_elements']==0
            del stored
            runner.atomic_json(out/'embedding_changes.json',changes)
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
                    a=groups[variant]['all'];print('SELECTIVE_ENCODING_RESULT',json.dumps(dict(role=role,month=month,variant=variant,
                        f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
                months[month]=dict(results=results,groups=groups)
            rows.append(dict(**item,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_metadata,initial_agreement=agreements,rows=rows))
            print('SELECTIVE_ENCODING_FIT_COMPLETE',json.dumps(dict(role=role,completed=len(rows),checkpoint_sha256=record['checkpoint_sha256'])),flush=True)
    assert len(rows)==2
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_metadata,initial_agreement=agreements,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed_fits=2,evaluations=20))
    print('SELECTIVE_ENCODING_COMPLETE',2,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
