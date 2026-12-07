"""Matched width4 continuations on1000ms inputs: CE, oldKD, deadline-teacherKD."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_teacher_outlier_exposure import MONTH_HASHES
from run_monthly_open_set import input_keys, summarize

READ=lambda p:json.loads(Path(p).read_text())


def materialize(source, target):
    raw=read_npz(source);x,changed=crop(raw['X']);data=dict(raw,X=x)
    if target.exists():
        cached=read_npz(target)
        assert set(cached)==set(data) and all(np.array_equal(cached[k],v) for k,v in data.items()),'Changed cropped artifact'
    else:
        target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,**data)
    return dict(source_sha256=runner.legacy.digest(source),cropped_sha256=runner.legacy.digest(target),
        rows=len(x),changed_rows=int(changed.sum()),raw_cropped_array_sha256=hashlib.sha256(x.astype('<i4').tobytes()).hexdigest())


def main(root):
    root=root.resolve();original=root/'expanded';report=root/'deadline_student_distillation'
    work=report/'work';work.mkdir(parents=True,exist_ok=True)
    parent=READ(root/'student_capacity/seed42/summary.json');assert parent['status']=='stage_complete'
    prior=next(r for r in parent['rows'] if r['role']=='kd_mix25');initial_path=Path(prior['run_dir'])/'best.pt'
    assert runner.legacy.digest(initial_path)==prior['checkpoint_sha256']=='90b8719b5850382e924fdff7f433f78a24d05103062ffb92e3ccfba429df0866'
    adapted=READ(root/'deadline_teacher_adaptation/summary.json');assert adapted['status']=='stage_complete'
    teacher=next(r for r in adapted['training'] if r['config']['train_input']=='1000ms')
    new_path=Path(teacher['run_dir'])/'best.pt';old_path=Path(prior['config']['teacher_path'])
    assert runner.legacy.digest(new_path)==teacher['record']['checkpoint_sha256']=='150dfa7755058ae3fbaa80c6d429f61580c617ea290dbd3eaf77ffe2cb85075e'
    assert runner.legacy.digest(old_path)==prior['config']['teacher_sha256']
    source_manifest=READ(original/'data_manifest.json');runner.legacy.CLASSES=source_manifest['classes']
    source_paths=[original/'train_seed42.npz',original/'validation.npz',root/'rejector_data/january_rejector_train.npz']
    assert all(runner.legacy.digest(p)==source_manifest['artifacts'][p.name] for p in source_paths[:2])
    assert runner.legacy.digest(source_paths[2])=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    inputs={p.name:materialize(p,work/p.name) for p in source_paths}
    for month,sha in MONTH_HASHES.items():
        p=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(p)==sha
        inputs[p.name]=materialize(p,report/'evaluation'/f'open_set_{month}_1000ms.npz')
    manifest=dict(classes=source_manifest['classes'],codes=source_manifest['codes'],deadline_ms=1000,
        artifacts={name:inputs[name]['cropped_sha256'] for name in ['train_seed42.npz','validation.npz','january_rejector_train.npz']},
        original_source_artifacts={name:inputs[name]['source_sha256'] for name in ['train_seed42.npz','validation.npz','january_rejector_train.npz']},
        protocol='PreserveallIDs/labels/dates; zero rawpackets afterfirst1000ms beforeclipping. NoSIZEaugmentation addedto studentinputs.')
    if (work/'data_manifest.json').exists():assert READ(work/'data_manifest.json')==manifest
    else:runner.atomic_json(work/'data_manifest.json',manifest)
    paths=[Path(__file__),Path(oe.__file__),Path(s.__file__),Path(s.teacher_lab.__file__),Path(g.__file__),
        Path(runner.__file__),Path(runner.legacy.__file__),Path(student_width4.__file__),Path(__import__('run_one_second_input').__file__),
        Path(__import__('run_monthly_open_set').__file__),Path(__import__('run_scaled_open_set').__file__),Path(__import__('run_teacher_outlier_exposure').__file__),
        initial_path,old_path,new_path,*source_paths,work/'data_manifest.json',work/'train_seed42.npz',work/'validation.npz',work/'january_rejector_train.npz']
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    base=dict(prior['config'],lr=.0003,max_epochs=20,patience=0,oe_weight=.1,train_input='1000ms',
        continuation_checkpoint_sha256=prior['checkpoint_sha256'],continuation_driver_sha256=runner.legacy.digest(__file__))
    direct={k:v for k,v in base.items() if not k.startswith('teacher_')}
    configs=[dict(direct,name='Deadline_student_CE',model='M3',alpha=0.,teacher_role='none'),
        dict(base,name='Deadline_student_KD_old',teacher_role='old'),
        dict(base,name='Deadline_student_KD_new',teacher_role='new',teacher_path=str(new_path),
             teacher_config=teacher['config'],teacher_sha256=teacher['record']['checkpoint_sha256'])]
    with student_width4.enabled():configs=[s.settings(c) for c in configs]
    assert all(c['batch']==128 and c['tau']==2 and c['feature_weight']==0 for c in configs)
    plan=dict(configs=configs,source_and_data_sha256=identity,inputs=inputs,initial_checkpoint=str(initial_path),
        protocol='Three20epochwidth4continuations; sameinitialweights,100000croppedJanuaryknownand10000croppedoutside rows,AdamW3e-4,batch128,OEweight0.1. CEversusKD(alpha0.5,tau2) witholdSIZEteacherornewdeadlineOEteacher.',
        checkpoint_selection='Highest1000msFebruaryknownmacro-F1 amongepochs1..20; CE tiebreak; no evaluationselection.',
        calibration='Matching1000msFebruaryvalidation only; temperatureand90%knownretentionthreshold reusedacross3months.',
        target_protocol='Bothteachers receive thesamecroppedknownstudentinputs; frozenlogitscachedinmemory, hashboundtoroworderedtrainingIDs.',
        limitations=['Single-seed adaptivecomparison, observedmonths, sameCESNETnetwork andartificial50/50prevalence.',
            'Allarmsstartfrom apreviouslyKDtrainedstudent, soCEiscontinuation,notCEfromscratch.',
            'TeacherchoiceisolatedbetweentwoKDarms; newteacher includesbothOEanddeadlinetraining, not anisolatedcomponentcomparison.',
            'UnknowncategoriesexposedinOE/pretraining; notgloballyunseenclasses. CPUlatencyunchangedarchitecture, notremeasured.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    raw,val,tx,vx,ty,vy=runner.training_data(work,42,5000,'cuda')
    negatives=read_npz(work/'january_rejector_train.npz');mask=negatives['y']<0
    assert len(raw['y'])==100000 and len(val['y'])==4000 and mask.sum()==10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negatives['date'][mask],'202501').all()
    assert all(not np.intersect1d(negatives['id'][mask],a['id']).size for a in [raw,val])
    negative=torch.from_numpy(runner.clip(negatives['X'][mask])).cuda()
    targets={'none':torch.zeros((len(ty),len(runner.legacy.CLASSES)),device='cuda')};target_meta={}
    for config in configs[1:]:
        model,sha=s.load_teacher(work,config);scores,_=s.teacher_targets(model.cuda(),tx);del model
        targets[config['teacher_role']]=scores
        target_meta[config['teacher_role']]=dict(teacher_sha256=sha,shape=list(scores.shape),
            logits_sha256=hashlib.sha256(scores.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
            training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest())
    runner.atomic_json(report/'targets.json',target_meta)
    initial=torch.load(initial_path,weights_only=True,map_location='cpu');rows=[];initial_hash=None
    names=READ(root/'evaluation/open_set_manifest.json')['app_names'];negative_keys=input_keys(negatives['X'][mask])
    with student_width4.enabled():
        for config in configs:
            runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
            record=oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets[config['teacher_role']],identity)
            record['selection']=plan['checkpoint_selection'];out=runner.output_dir(work,config);runner.atomic_json(out/'metrics.json',record)
            initial_hash=record['initial_sha256'] if initial_hash is None else initial_hash
            assert record['initial_sha256']==initial_hash
            model,_,_=g.load_run(work,out,'cuda')
            february={variant:runner.metrics(val['y'],g.scores(model,val['X'],config,'cuda',variant).argmax(1).numpy()) for variant in ['baseline','size0.95','size1.05']}
            assert february['baseline']['macro_f1']==record['val']['macro_f1'];del model
            months={};calibration=None
            for month in MONTH_HASHES:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month),completed=len(rows)))
                path=report/'evaluation'/f'open_set_{month}_1000ms.npz';data=read_npz(path)
                assert not np.intersect1d(data['id'],negatives['id'][mask]).size
                result=g.evaluate(work,out,path,variants=['baseline'],save_predictions=True)
                directory=out/'generalization'/path.stem;cal=READ(directory/'calibration.json')
                if calibration is None:calibration=cal
                else:assert cal==calibration
                pred=read_npz(directory/'baseline_predictions.npz');assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
                masks={'all':np.ones(len(data['y']),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
                months[month]=dict(results=result,groups={n:summarize(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,m) for n,m in masks.items()})
                a=months[month]['groups']['all']
                print('DEADLINE_STUDENT_MONTH',json.dumps(dict(label=config['name'],month=month,known_f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            rows.append(dict(config=config,record=record,run_dir=str(out),february=february,calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=rows))
    assert len(rows)==3 and runner.legacy.digest(initial_path)==prior['checkpoint_sha256']
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=3))
    print('DEADLINE_STUDENT_COMPLETE',3,flush=True)


def self_check():
    # Catches label/ID changes, source mutation, and silently reusing a changed artifact.
    with tempfile.TemporaryDirectory() as tmp:
        source,target=Path(tmp)/'source.npz',Path(tmp)/'crop.npz'
        x=np.zeros((2,3,30),np.int32);x[:,0,:3]=[[0,1000,1],[0,400,600]]
        x[:,1,:3]=[1,-1,1];x[:,2,:3]=[80,160,240]
        np.savez_compressed(source,X=x,id=np.array([8,9],np.uint32),y=np.array([0,1]),date=np.array(['20250101','20250102']))
        original=source.read_bytes();a=materialize(source,target);data=read_npz(target)
        assert data['X'][:,1,:3].tolist()==[[1,-1,0],[1,-1,1]]
        assert data['id'].tolist()==[8,9] and data['y'].tolist()==[0,1] and data['date'].tolist()==['20250101','20250102']
        assert source.read_bytes()==original and a==materialize(source,target)
        data['y'][0]=-1;np.savez_compressed(target,**data)
        try:materialize(source,target)
        except AssertionError:pass
        else:raise AssertionError('Changed cached labels accepted')
    logits=torch.tensor([[2.,-1.,0.],[0.,1.,2.]],requires_grad=True);labels=torch.tensor([0,2])
    direct=torch.nn.functional.cross_entropy(logits,labels)
    actual=runner.legacy.loss_fn(logits,labels,torch.zeros_like(logits),alpha=0.,tau=2.)
    torch.testing.assert_close(actual,direct)
    torch.testing.assert_close(torch.autograd.grad(actual,logits,retain_graph=True)[0],torch.autograd.grad(direct,logits)[0])
    print('PASS: croppedartifacts preserveIDs/labels/date/source, rejectmodifiedcache; alpha0lossandgradients equalCE')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
