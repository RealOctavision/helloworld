"""One fixed 500ms continuation from the same initialization as the 1s teacher."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab as t
import generalization_lab as g
import run_teacher_outlier_exposure as oe
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped
from run_deadline_teacher_ensemble import evaluate_scores, ANCHORS
from run_monthly_open_set import input_keys
from run_quic22_week47 import evaluate_quic22

READ=lambda p:json.loads(Path(p).read_text())
INITIALS={42:'a44866104cc6b4e63dff8fdb4e4e1be2db50e19e8b25b213ff73cab3eb646084',
    43:'195ba341e5611fd4cca4d95c36def294c92185514aecb6f1b0cd6896ffcbe60f',
    44:'33f680c7bddafb05b8ffd2726d66a5ac6352b1949c5571d91781bfea68a2e11b'}
NAME='Deadline_teacher_500ms'


def training_tensors(raw,val,negative,device):
    convert=lambda x:torch.from_numpy(runner.clip(cropped(x,500))).to(device)
    return convert(raw['X']),torch.from_numpy(raw['y']).to(device),convert(val['X']),torch.from_numpy(val['y']).to(device),convert(negative)


def main(root,seed=42):
    assert seed in INITIALS
    initial_sha=INITIALS[seed]
    root=root.resolve();work=root/f'scaled_size_mixture/seed{seed}/mix25'
    out=root/'deadline_teacher_500ms_adaptation' if seed==42 else root/f'deadline_teacher_500ms_seed_confirmation/seed{seed}'
    previous=READ(root/'deadline_teacher_adaptation/summary.json') if seed==42 else READ(root/'deadline_teacher_seed_confirmation/summary.json')['seeds'][str(seed)]
    assert previous['status']=='stage_complete'
    old=next(x for x in previous['training'] if x['config']['name']=='Deadline_teacher_1000ms')
    assert old['record']['checkpoint_sha256']==ANCHORS[seed]
    checkpoint=work/f'runs/seed{seed}_n5000/OE_teacher_uniform01/best.pt'
    assert runner.legacy.digest(checkpoint)==old['config']['continuation_checkpoint_sha256']==initial_sha
    # Match all existing training code, initialization and data used in the 1s arm.
    used={str(p.relative_to(root)) for p in [checkpoint,work/'data_manifest.json',work/f'train_seed{seed}.npz',work/'validation.npz',root/'rejector_data/january_rejector_train.npz']}
    original_identity={name:sha for name,sha in old['record']['source_hashes'].items() if name.startswith('code/') or name in used}
    assert used<=set(original_identity)
    for name,sha in original_identity.items():assert runner.legacy.digest(root/name)==sha,name
    manifest=READ(work/'data_manifest.json');runner.legacy.CLASSES=manifest['classes']
    config=t.settings(dict(old['config'],name=NAME,train_input='500ms',selection_input='500ms',continuation_checkpoint_sha256=initial_sha))
    assert config['seed']==seed
    assert config['bn_freeze'] and config['max_epochs']==20 and config['lr']==.0001 and config['batch']==256 and config['oe_weight']==.1
    assert {k:v for k,v in config.items() if k not in ['name','train_input','selection_input']}=={k:v for k,v in old['config'].items() if k not in ['name','train_input','selection_input']}
    raw=read_npz(work/f'train_seed{seed}.npz');val=read_npz(work/'validation.npz');negative_data=read_npz(root/'rejector_data/january_rejector_train.npz')
    outside=negative_data['y']<0;negative=negative_data['X'][outside]
    assert np.array_equal(np.bincount(raw['y']),[5000]*20) and len(val['y'])==4000 and len(negative)==10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negative_data['date'][outside],'202501').all()
    assert not np.intersect1d(raw['id'],val['id']).size
    assert all(not np.intersect1d(negative_data['id'][outside],x['id']).size for x in [raw,val])
    baseline_path=root/'deadline_latency_budget/summary.json' if seed==42 else root/f'deadline_latency_seed_confirmation/seed{seed}/summary.json'
    baseline=READ(baseline_path);assert baseline['status']=='stage_complete' and baseline['plan']['checkpoint_sha256']==ANCHORS[seed]
    identity={**original_identity,**{str(Path(p).relative_to(root)):runner.legacy.digest(p) for p in [__file__,__import__('run_deadline_latency_budget').__file__,__import__('run_quic22_week47').__file__]}}
    plan=dict(seed=seed,config=config,initial_checkpoint_sha256=initial_sha,source_hashes=identity,baseline_summary_sha256=runner.legacy.digest(baseline_path),
        new_neural_fits=1,new_scalar_temperature_fits=1,new_test_forwards=4,
        protocol='Same per-seed predeadlineOE initialization, January100k known SIZE-mixture, January10k outside, matched streams, AdamW1e-4/batch256/20epochs and CE+0.1uniformOE as existing1s arm. Inclusive500ms crop for known/negative/validation. Select highest February500ms macroF1, CE tiebreak. February-only temperature and globalMSP10thquantile threshold.',
        limitations=['Adaptive single-seed pipeline comparison on existing CESNET cohorts. Crop and validation-selection input change together; not isolated causal effect.',
            'Sameorganization2022reverseperiod, not independentnetwork. Outside classes pretraining/OE exposed.',
            'Shared exact-input exclusion is union of January outside inputs at full/1000/500ms; it does not exclude near duplicates or category exposure.',
            'Matched-retention thresholds use evaluation labels for diagnostics, not deployment.'],
        input_changes={name:int(np.any(cropped(x,500)!=cropped(x,1000),axis=(1,2)).sum()) for name,x in [('known_training',raw['X']),('negative_training',negative),('validation',val['X'])]})
    out.parent.mkdir(exist_ok=True);out.mkdir(exist_ok=False);runner.atomic_json(out/'plan.json',plan)
    assert not runner.output_dir(work,config).exists(),'Inspect prior attempt before running'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    runner.atomic_json(out/'progress.json',dict(status='training'))
    initial=torch.load(checkpoint,weights_only=True,map_location='cpu');tensors=training_tensors(raw,val,negative,'cuda')
    record=oe.train(work,config,initial,tensors,identity);del tensors
    assert record['initial_sha256']==old['record']['initial_sha256'] and record['epochs_run']==20 and record['bn_buffers_unchanged']
    record['selection']='Highest February500ms macro-F1 among epochs1..20; CE tiebreak; no evaluation selection'
    run=runner.output_dir(work,config);runner.atomic_json(run/'metrics.json',record)
    model,loaded,_=g.load_run(work,run,'cuda');assert loaded==config;model.requires_grad_(False)
    logits=g.scores(model,cropped(val['X'],500),config,'cuda');pred=logits.argmax(1).numpy()
    assert runner.metrics(val['y'],pred)==record['val']
    temperature,calibration=g.temperature_fit(logits,val['y']);conf=g.confidence(logits,temperature)
    calibration.update(temperature=temperature,rejection_threshold=float(np.quantile(conf,.1,method='lower')),known_retention=float((conf>=np.quantile(conf,.1,method='lower')).mean()),fit_split='February500ms known validation only')
    runner.atomic_json(out/'calibration.json',calibration)
    np.savez_compressed(out/'validation_predictions.npz',id=val['id'],y=val['y'],pred=pred,confidence=conf,logits=logits.numpy())
    keys=input_keys(np.concatenate([negative,cropped(negative,1000),cropped(negative,500)]));rows=[]
    names=READ(root/'evaluation/open_set_manifest.json');development=np.concatenate([raw['id'],val['id'],negative_data['id'][outside]])
    for cohort,sha in {**oe.MONTH_HASHES,'QUIC22_Week47':'f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'}.items():
        is_quic22=cohort=='QUIC22_Week47';path=root/'cross_period_quic22/cohort_raw.npz' if is_quic22 else root/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(path)==sha;data=read_npz(path)
        assert len(data['id'])==len(np.unique(data['id']))==200000 and not np.intersect1d(data['id'],development).size
        data['X']=cropped(data['X'],500)
        if is_quic22:
            directory=root/'deadline_staged_quic22' if seed==42 else root/f'deadline_staged_quic22_seed_confirmation/seed{seed}'
            reference=next(x for x in READ(directory/'summary.json')['rows'] if x['label']=='500');oldpath=directory/'500_predictions.npz'
        else:
            reference=next(x for x in baseline['rows'] if x['month']==cohort and x['deadline_ms']==500);oldpath=root/reference['predictions_path']
        assert runner.legacy.digest(oldpath)==reference['predictions_sha256'];oldpred=read_npz(oldpath)
        assert all(np.array_equal(oldpred[k],data[k]) for k in ['id','y'])
        masks=dict(all=np.ones(len(data['id']),bool),without_either_negative_input=~np.isin(input_keys(data['X']),keys))
        runner.atomic_json(out/'progress.json',dict(status='evaluating',cohort=cohort,completed=len(rows)))
        logits=g.scores(model,data['X'],config,'cuda');pred=logits.argmax(1).numpy();conf=g.confidence(logits,temperature)
        def evaluate(prediction,score,threshold):
            if not is_quic22:return evaluate_scores(data,prediction,score,threshold,names['app_names'],masks)
            codes=READ(root/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes']
            return {name:evaluate_quic22({k:data[k][mask] for k in ['y','app']},prediction[mask],score[mask],threshold,codes)['all'] for name,mask in masks.items()}
        groups=evaluate(pred,conf,calibration['rejection_threshold']);oldgroups=evaluate(oldpred['pred'],oldpred['confidence'],baseline['calibrations']['500']['rejection_threshold'])
        assert oldgroups['all']==reference['groups']['all']
        predictionpath=out/(cohort+'_predictions.npz');np.savez_compressed(predictionpath,id=data['id'],y=data['y'],pred=pred,confidence=conf,logits=logits.numpy())
        row=dict(cohort=cohort,groups=groups,baseline=oldgroups,predictions_sha256=runner.legacy.digest(predictionpath),baseline_predictions_sha256=reference['predictions_sha256'])
        rows.append(row);runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,record=record,calibration=calibration,rows=rows))
        a=groups['all'];b=oldgroups['all'];print('TEACHER500_RESULT',json.dumps(dict(cohort=cohort,f1=a['metrics']['natural']['macro_f1'],baseline_f1=b['metrics']['natural']['macro_f1'],named_far90=next(x['named_false_accept'] for x in a['matched'] if x['target_known_retention']==.9),fixed_named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
    assert runner.legacy.digest(checkpoint)==initial_sha and len(rows)==4
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,record=record,calibration=calibration,rows=rows,run_dir=str(run),validation_predictions_sha256=runner.legacy.digest(out/'validation_predictions.npz')))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',epochs=20,completed=4))
    print('DEADLINE_TEACHER500_COMPLETE',record['selected_epoch'],flush=True)


def self_check():
    x=np.zeros((2,3,30),np.int32);x[:,0,:3]=[0,500,1];x[:,1,:3]=[1,-1,1];x[:,2,:3]=[80,160,240]
    before=x.copy();raw=dict(X=x,y=np.array([0,1]));val=dict(X=x.copy(),y=np.array([1,0]))
    tx,ty,vx,vy,nx=training_tensors(raw,val,x,'cpu')
    assert all(z[0,1,:3].tolist()==[1,-1,0] for z in [tx,vx,nx])
    assert ty.tolist()==[0,1] and vy.tolist()==[1,0] and np.array_equal(x,before)
    print('PASS: inclusive500ms on train/validation/negative, labels retained and no source mutation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root,a.seed)
    else:p.error('--root required')
