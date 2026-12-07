"""Three fresh heads on a date-disjoint training-only validation split."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
import student_lab as s
from run_frozen_rejector import features,read_npz
from run_ucdavis19_probe import fit_head,probabilities,metrics


def main(root,second_block=False):
    root=root.resolve();out=root/('ucdavis19_second_date_block' if second_block else 'ucdavis19_date_validation');parent=root/'ucdavis19_head_policy'
    prior=json.loads((parent/'summary.json').read_text());assert prior['status']=='stage_complete'
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==prior['plan']['input_sha256']
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==prior['plan']['source_sha256']
    raw=read_npz(root/'ucdavis19/inputs.npz');mask=raw['partition']=='pretraining';data={k:v[mask] for k,v in raw.items()};del raw
    dates=np.array([datetime.fromtimestamp(t,timezone.utc).strftime('%Y-%m-%d') for t in data['first_timestamp']])
    heldout=(['2018-04-02','2018-04-04','2018-04-05','2018-06-01','2018-06-21'] if second_block
             else ['2018-04-03','2018-04-06','2018-06-05','2018-06-22'])
    val=np.isin(dates,heldout)
    hashes=runner.split_hashes(runner.clip(data['X_1s']));purged=(~val)&np.isin(hashes,hashes[val]);fit=~val&~purged
    assert len(data['y'])==6439 and not set(dates[fit])&set(dates[val]) and not set(hashes[fit])&set(hashes[val])
    assert set(data['y'][fit])==set(data['y'][val])==set(range(5))
    old=read_npz(parent/'split.npz');assert np.array_equal(old['id'],data['id']);mix=old['mixed_one_second']
    ref=prior['plan']['model'];out.mkdir(exist_ok=False)
    plan=dict(model=ref,heldout_dates=heldout,date_block=2 if second_block else 1,fit_rows=int(fit.sum()),validation_rows=int(val.sum()),purged_training_rows=int(purged.sum()),
        fit_support=np.bincount(data['y'][fit],minlength=5).tolist(),validation_support=np.bincount(data['y'][val],minlength=5).tolist(),
        policy='Whole UTC dates fixed from source-training class/date counts before this block scores, retaining all five classes on both sides. Purge fit rows with exact1s clipped inputs identical to validation. Same fixed mixture assignments and C1 as preceding grouped check; fresh heads/scalers; validation input always exact1s.',
        limitations='Single deliberately coverage-preserving date block; not random or a population estimate. Capture/session independence unknown. No human/script evaluation or policy selection in this stage.',
        source_sha256=prior['plan']['source_sha256'],driver_sha256=runner.legacy.digest(__file__),input_sha256=prior['plan']['input_sha256'],parent_sha256=runner.legacy.digest(parent/'summary.json'))
    runner.atomic_json(out/'plan.json',plan);np.savez_compressed(out/'split.npz',id=data['id'],y=data['y'],date=dates,fit=fit,validation=val,purged=purged,mixed_one_second=mix)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    run=Path(ref['run_dir']);model,config,record=g.load_run(run.parents[2],run,'cuda');model.requires_grad_(False)
    assert record['checkpoint_sha256']==ref['checkpoint_sha256'];before=s.parameter_digest(model)
    full=features(model,data['X_prefix'],config)[0];short=features(model,data['X_1s'],config)[0];rows=[]
    for policy,x in [('first30',full),('one_second',short),('mix50',np.where(mix[:,None],short,full))]:
        params,iterations=fit_head(x[fit],data['y'][fit]);pred=probabilities(short[val],params).argmax(1)
        np.savez_compressed(out/(policy+'_head.npz'),**params)
        np.savez_compressed(out/(policy+'_predictions.npz'),id=data['id'][val],y=data['y'][val],pred=pred)
        row=dict(policy=policy,iterations=iterations,metrics=metrics(data['y'][val],pred));rows.append(row)
        print('UCDAVIS_DATE_RESULT',json.dumps(row),flush=True)
    assert s.parameter_digest(model)==before
    result=dict(status='stage_complete',plan=plan,rows=rows,new_linear_fits=3,neural_fits=0,external_evaluations=0,
        artifacts={p.name:runner.legacy.digest(p) for p in out.glob('*.npz')})
    runner.atomic_json(out/'summary.json',result);print('UCDAVIS_DATE_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--second-block',action='store_true');args=parser.parse_args();main(args.root,args.second_block)
