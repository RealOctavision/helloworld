"""Select a teacher head-input policy using only grouped source-training validation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
import runner
import generalization_lab as g
import student_lab as s
from run_frozen_rejector import features,read_npz
from run_ucdavis19_probe import fit_head,probabilities,metrics


def main(root):
    root=root.resolve();source=root/'ucdavis19_probe';out=root/'ucdavis19_head_policy'
    original=json.loads((source/'summary.json').read_text());assert original['status']=='stage_complete'
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==original['plan']['input_sha256']
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==original['plan']['sources']['run_ucdavis19_probe.py']
    data=read_npz(root/'ucdavis19/inputs.npz');train=data['partition']=='pretraining';test=~train;y=data['y'][train]
    groups=runner.split_hashes(runner.clip(data['X_1s'][train]));seed=20261016
    fit,val=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    assert not set(groups[fit])&set(groups[val]) and set(y[fit])==set(y[val])==set(range(5))
    rng=np.random.default_rng(seed);mix=np.zeros(len(y),bool)
    for label in range(5):
        indices=np.flatnonzero(y==label);mix[rng.choice(indices,size=len(indices)//2,replace=False)]=True
    ref=next(r for r in original['plan']['models'] if r['label']=='teacher_1000ms');policies=['first30','one_second','mix50']
    out.mkdir(exist_ok=False)
    plan=dict(model=ref,policies=policies,seed=seed,split='First of5 StratifiedGroupKFold folds, grouped by clipped exact1s PPI; only6439 pretraining flows',
        fit_rows=len(fit),validation_rows=len(val),fit_support=np.bincount(y[fit],minlength=5).tolist(),validation_support=np.bincount(y[val],minlength=5).tolist(),
        mixture='Same training flow count; fixed class-stratified half of flows use exact1s and the rest first30. No duplication/reweighting.',
        selection='Validation exact1s macroF1, then accuracy, then policy order first30/one_second/mix50. Fresh head and scaler per policy; C1 remains fixed.',
        final_evaluation='Choose policy before evaluating233 human/script flows. Reuse exact matching full-training head when available; fit at most one new mixed head.',
        limitations='Exploratory follow-up after author test partitions were observed; this does not reset them to an independent test. Single grouped split, not capture-independent CV.',
        driver_sha256=runner.legacy.digest(__file__),source_sha256=runner.legacy.digest(root/'code/run_ucdavis19_probe.py'),input_sha256=original['plan']['input_sha256'])
    runner.atomic_json(out/'plan.json',plan)
    np.savez_compressed(out/'split.npz',id=data['id'][train],y=y,fit=fit,validation=val,mixed_one_second=mix,group=groups)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    run=Path(ref['run_dir']);model,config,record=g.load_run(run.parents[2],run,'cuda');model.requires_grad_(False)
    assert record['checkpoint_sha256']==ref['checkpoint_sha256'];before=s.parameter_digest(model)
    # Extract only source-training inputs until the policy selection is saved.
    full=features(model,data['X_prefix'][train],config)[0];short=features(model,data['X_1s'][train],config)[0]
    views=dict(first30=full,one_second=short,mix50=np.where(mix[:,None],short,full));rows=[]
    for policy in policies:
        params,iterations=fit_head(views[policy][fit],y[fit]);pred=probabilities(short[val],params).argmax(1)
        np.savez_compressed(out/(policy+'_cv_head.npz'),**params)
        np.savez_compressed(out/(policy+'_cv_predictions.npz'),id=data['id'][train][val],y=y[val],pred=pred)
        row=dict(policy=policy,iterations=iterations,metrics=metrics(y[val],pred));rows.append(row)
        print('UCDAVIS_POLICY_VALIDATION',json.dumps(row),flush=True)
    chosen=max(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['accuracy'],-policies.index(r['policy'])))['policy']
    runner.atomic_json(out/'selection.json',dict(policy=chosen,rows=rows,selected_before_external_evaluation=True))
    if chosen=='mix50':
        params,_=fit_head(views[chosen],y);additional_fit=1
    else:
        mode={'first30':'X_prefix','one_second':'X_1s'}[chosen]
        previous=next(r for r in original['rows'] if r['representation']=='teacher_1000ms' and r['input']==mode)
        path=source/('teacher_1000ms_'+mode)/'head.npz';assert runner.legacy.digest(path)==previous['artifacts']['head.npz']
        params=read_npz(path);additional_fit=0
    np.savez_compressed(out/'selected_head.npz',**params)
    tx=features(model,data['X_1s'][test],config)[0];prob=probabilities(tx,params);pred=prob.argmax(1)
    hashes=runner.split_hashes(runner.clip(data['X_1s']));novel=~np.isin(hashes[test],hashes[train]);groups={}
    for partition in np.unique(data['partition'][test]):
        m=data['partition'][test]==partition
        groups[partition]={name:metrics(data['y'][test][z],pred[z]) for name,z in [('all',m),('novel_input',m&novel)]}
    np.savez_compressed(out/'predictions.npz',id=data['id'][test],y=data['y'][test],partition=data['partition'][test],pred=pred,probability=prob,novel_input=novel)
    assert s.parameter_digest(model)==before and runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
    result=dict(status='stage_complete',plan=plan,selected_policy=chosen,validation=rows,new_linear_fits=3+additional_fit,groups=groups,
        artifacts={p.name:runner.legacy.digest(p) for p in out.glob('*.npz')})
    runner.atomic_json(out/'summary.json',result);print('UCDAVIS_HEAD_POLICY_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
