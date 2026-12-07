"""Frozen three-student SIZE stress; reuse clean calibration and cached clean predictions."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import generalization_lab as g
from run_deadline_teacher_ensemble import evaluate_scores, READ
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys
from run_teacher_outlier_exposure import MONTH_HASHES

VARIANTS=['size0.95','size1.05']
SPECS=[('continuous','deadline_student_distillation','Deadline_student_KD_new','14668d9ce362132999aca5a6e0b871692f90cca4227c87f310e6f02c780d3fdd'),
       ('learned','deadline_encoding_student','Deadline_student_encoding','669bdf23df42ac6119af9d8c9ad202bf1f8538b3d47ab163e73669bef1d9cd46'),
       ('ple','deadline_encoding_control','Deadline_student_encoding_PLE','3f4b29a7e8223c55d66071ec0cf8a4e02909aa438cb61e5bd7a851b8b8cca172')]


def shift_stats(raw,variant):
    before=runner.clip(raw);after=runner.clip(g.perturb(raw,variant,np.random.default_rng(20261001)))
    valid=before[:,1]!=0
    assert np.array_equal(before[:,:2],after[:,:2]),'SIZE stress changed timing/direction'
    changed=(before[:,2]!=after[:,2]) & valid
    return dict(valid_packets=int(valid.sum()),changed_packets=int(changed.sum()),
        changed_flows=int(changed.any(1).sum()),upper_clipped_packets=int(((after[:,2]==1500)&valid).sum()))


def main(root):
    root=root.resolve();report=root/'deadline_encoding_size_stress';report.mkdir(exist_ok=True)
    candidates=[];paths=[Path(__file__),Path(g.__file__),Path(runner.__file__),Path(s.__file__),
        Path(student_width4.__file__),Path(encoding.__file__),Path(runner.legacy.__file__),
        Path(__import__('run_deadline_teacher_ensemble').__file__),Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('run_scaled_open_set').__file__),Path(__import__('analyze_matched_coverage').__file__)]
    for role,study,label,sha in SPECS:
        p=root/study/'summary.json';summary=READ(p);assert summary['status']=='stage_complete'
        row=next(x for x in summary['rows'] if x['config']['name']==label)
        run=Path(row['run_dir']);assert row['record']['checkpoint_sha256']==sha==runner.legacy.digest(run/'best.pt')
        candidates.append(dict(role=role,label=label,run_dir=str(run),work=str(run.parents[2]),
            config=row['config'],checkpoint_sha256=sha,calibration=row['calibration'],monthly=row['months']))
        paths.extend([p,run/'best.pt',run/'config.json',run/'metrics.json',run/'validation_predictions.npz',run.parents[2]/'data_manifest.json'])
    old=READ(root/'deadline_student_distillation/summary.json')
    encoded=READ(root/'deadline_encoding_student/summary.json')
    work=root/'deadline_student_distillation/work'
    validation_path=work/'validation.npz';negative_path=work/'january_rejector_train.npz'
    for p in [validation_path,negative_path]:assert runner.legacy.digest(p)==old['plan']['inputs'][p.name]['cropped_sha256']
    validation=read_npz(validation_path);negative=read_npz(negative_path)
    negative_keys=input_keys(negative['X'][negative['y']<0])
    manifest_path=root/'evaluation/open_set_manifest.json';manifest=READ(manifest_path)
    paths.extend([validation_path,negative_path,manifest_path]);inputs={}
    for month,sha in MONTH_HASHES.items():
        source=root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        receipt=encoded['plan']['evaluation_inputs'][month]
        assert receipt['source_sha256']==sha and runner.legacy.digest(source)==receipt['cropped_sha256']
        inputs[month]=dict(path=str(source),**receipt)
    clean_refs={}
    for c in candidates:
        for month in MONTH_HASHES:
            p=Path(c['run_dir'])/f'generalization/open_set_{month}_1000ms/baseline_predictions.npz'
            sha=c['monthly'][month]['results']['baseline']['predictions_sha256'];assert runner.legacy.digest(p)==sha
            clean_refs[c['role']+'_'+month]=dict(path=str(p),sha256=sha)
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    plan=dict(candidates=[{k:v for k,v in c.items() if k!='monthly'} for c in candidates],inputs=inputs,
        clean_references=clean_refs,source_and_data_sha256=identity,variants=VARIANTS,new_fits=0,stress_evaluations=18,
        transform='Existing g.perturb: multiply raw cropped SIZE by0.95/1.05, np.rint, then runner.clip. Timing/direction/padding and1second membership unchanged.',
        calibration='Reuse each frozen clean-February temperature and90%known-retention threshold; no refit or stress-dependent operating threshold.',
        diagnostic_mask='Exclude original clean inputs exactly matching January negative training patterns. Same row mask for clean and both stress variants.',
        limitations=['One seed, repeatedly observed CESNET months; synthetic SIZE perturbations, not a measured new network.',
            'Labels assumed unchanged by synthetic scaling. Size clipping at1500 can attenuate the intended change.',
            'Known retention matching is a diagnostic, not a deployable threshold selected from evaluation labels.',
            'Outside classes may be exposed in pretraining/OE; not a globally unseen-class experiment.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    models=[];validation_checks=[]
    with encoding.enabled():
        for c in candidates:
            model,config,record=g.load_run(c['work'],c['run_dir'],'cuda');model.requires_grad_(False)
            assert record['checkpoint_sha256']==c['checkpoint_sha256'] and runner.legacy.CLASSES==manifest['classes']
            logits=g.scores(model,validation['X'],config,'cuda');saved=read_npz(Path(c['run_dir'])/'validation_predictions.npz')
            assert np.array_equal(saved['y'],validation['y']) and np.array_equal(saved['pred'],logits.argmax(1).numpy())
            q=float(np.quantile(g.confidence(logits,c['calibration']['temperature']),.1,method='lower'))
            error=abs(q-c['calibration']['rejection_threshold']);assert error<=1e-7
            validation_checks.append(dict(role=c['role'],rows=len(validation['y']),exact_argmax=True,threshold_absolute_error=error))
            models.append((model,config))
    runner.atomic_json(report/'validation_replay.json',validation_checks)
    print('ENCODING_SIZE_REPLAY',json.dumps(validation_checks),flush=True)
    rows=[];clean_rows=[];transforms={}
    for month,receipt in inputs.items():
        data=read_npz(receipt['path']);assert len(data['id'])==len(np.unique(data['id']))==200000
        assert np.char.startswith(data['date'],month).all()
        assert not np.intersect1d(data['id'],validation['id']).size and not np.intersect1d(data['id'],negative['id']).size
        masks={'all':np.ones(len(data['y']),bool),'without_original_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
        transforms[month]={v:shift_stats(data['X'],v) for v in VARIANTS}
        for c,(model,config) in zip(candidates,models):
            ref=clean_refs[c['role']+'_'+month];pred=read_npz(ref['path'])
            assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
            groups=evaluate_scores(data,pred['pred'],pred['confidence'],c['calibration']['rejection_threshold'],manifest['app_names'],masks)
            assert groups['all']['metrics']['natural']['macro_f1']==c['monthly'][month]['results']['baseline']['metrics']['natural']['macro_f1']
            clean_rows.append(dict(role=c['role'],label=c['label'],month=month,groups=groups,reference=ref))
            out=report/c['role']/month;out.mkdir(parents=True,exist_ok=True)
            for variant in VARIANTS:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',role=c['role'],month=month,variant=variant,completed=len(rows)))
                record_path=out/f'{variant}.json';prediction_path=out/f'{variant}_predictions.npz'
                if record_path.exists():
                    result=READ(record_path);assert runner.legacy.digest(prediction_path)==result['predictions_sha256']
                else:
                    logits=g.scores(model,data['X'],config,'cuda',variant)
                    p=logits.argmax(1).numpy();confidence=g.confidence(logits,c['calibration']['temperature'])
                    groups=evaluate_scores(data,p,confidence,c['calibration']['rejection_threshold'],manifest['app_names'],masks)
                    np.savez_compressed(prediction_path,id=data['id'],y=data['y'],pred=p.astype(np.int16),confidence=confidence)
                    result=dict(role=c['role'],label=c['label'],month=month,variant=variant,groups=groups,
                        predictions_path=str(prediction_path),predictions_sha256=runner.legacy.digest(prediction_path))
                    runner.atomic_json(record_path,result)
                rows.append(result);a=result['groups']['all']
                print('ENCODING_SIZE_RESULT',json.dumps(dict(role=c['role'],month=month,variant=variant,
                    f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
                runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,validation_checks=validation_checks,transforms=transforms,clean=clean_rows,rows=rows))
    assert len(rows)==18 and len(clean_rows)==9
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,validation_checks=validation_checks,transforms=transforms,clean=clean_rows,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=18))
    print('ENCODING_SIZE_COMPLETE',18,flush=True)


def self_check():
    raw=np.zeros((2,3,30),dtype=np.int32);raw[0,1,:6]=[1,-1,1,-1,1,1]
    raw[0,0,:6]=[0,10,20,30,40,50];raw[0,2,:6]=[1,31,100,1499,1500,2000]
    for variant,expected in [('size0.95',[1,29,95,1424,1425,1500]),('size1.05',[1,33,105,1500,1500,1500])]:
        actual=runner.clip(g.perturb(raw,variant,np.random.default_rng(1)))
        assert np.array_equal(actual[0,2,:6],expected) and not actual[1].any()
        stats=shift_stats(raw,variant);assert stats['valid_packets']==6 and stats['changed_flows']==1
    print('PASS: SIZE multiply-round-clip order, unchanged time/direction/padding and empty rows')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root or --self-check required')
