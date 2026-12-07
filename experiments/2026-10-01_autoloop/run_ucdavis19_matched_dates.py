"""Matched640-row date-transfer diagnostic: same evaluation flows and class counts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from run_ucdavis19_probe import fit_head,probabilities,metrics

HELDOUT=['2018-04-02','2018-04-04','2018-04-05','2018-06-01','2018-06-21']


def cohorts(y,dates,keys):
    rng=np.random.default_rng(20261017);pool=np.isin(dates,HELDOUT)
    def choose(eligible,exclude):
        seen=set(exclude);chosen=[]
        for label in range(5):
            picked=[]
            for i in rng.permutation(np.flatnonzero(eligible&(y==label))):
                if keys[i] in seen:continue
                picked.append(int(i));seen.add(keys[i])
                if len(picked)==128:break
            assert len(picked)==128,('Too few distinct eligible inputs',label,len(picked))
            chosen.extend(picked)
        return np.array(chosen,dtype=np.int64)
    val=choose(pool,set());same=choose(pool,keys[val]);different=choose(~pool,keys[val])
    for indices in [val,same,different]:
        assert len(indices)==len(set(keys[indices]))==640 and np.array_equal(np.bincount(y[indices],minlength=5),[128]*5)
    for indices in [same,different]:assert not set(keys[indices])&set(keys[val]) and not set(indices)&set(val)
    assert not set(dates[different])&set(dates[val]) and set(dates[same])<=set(dates[val])
    return dict(validation=val,same_dates=same,different_dates=different)


def main(root):
    import torch
    import runner
    import teacher_lab
    import generalization_lab as g
    import student_lab as s
    from run_frozen_rejector import features,read_npz
    root=root.resolve();out=root/'ucdavis19_matched_dates'
    parent=json.loads((root/'ucdavis19_second_date_block/summary.json').read_text())
    assert parent['status']=='stage_complete' and parent['plan']['heldout_dates']==HELDOUT
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==parent['plan']['input_sha256']
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==parent['plan']['source_sha256']
    raw=read_npz(root/'ucdavis19/inputs.npz');mask=raw['partition']=='pretraining';data={k:v[mask] for k,v in raw.items()};del raw
    dates=np.array([datetime.fromtimestamp(t,timezone.utc).strftime('%Y-%m-%d') for t in data['first_timestamp']])
    clipped=runner.clip(data['X_1s']);keys=runner.split_hashes(clipped);split=cohorts(data['y'],dates,keys)
    assert len(data['y'])==6439
    ref=parent['plan']['model'];public=root/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(public)==teacher_lab.PUBLIC_SHA256
    out.mkdir(exist_ok=False)
    plan=dict(teacher=ref,public_checkpoint_sha256=teacher_lab.PUBLIC_SHA256,seed=20261017,per_class=128,train_rows=640,validation_rows=640,
        representations=['raw_linear','public_refined','teacher_1000ms'],train_pools=['same_dates','different_dates'],heldout_dates=HELDOUT,
        selection='Fixed seed samples128 distinct clipped1s inputs per class for evaluation from the second date block. Then128 perclass training inputs from same dates or other dates, excluding every evaluation input hash. Training count, class balance, evaluation IDs, C1 and exact1s input are matched.',
        limitations='Source-training partition only; human/script partitions are not evaluated. Same date is not a verified common capture/session. Different source pools still differ in traffic composition; this is a controlled diagnostic, not proof of date causality. One sample order.',
        date_support={name:dict(zip(*np.unique(dates[ix],return_counts=True))) for name,ix in split.items()},
        shared_training_input_hashes=len(set(keys[split['same_dates']])&set(keys[split['different_dates']])),
        input_sha256=parent['plan']['input_sha256'],source_sha256=parent['plan']['source_sha256'],driver_sha256=runner.legacy.digest(__file__))
    plan['date_support']={k:{d:int(n) for d,n in v.items()} for k,v in plan['date_support'].items()}
    runner.atomic_json(out/'plan.json',plan)
    np.savez_compressed(out/'split.npz',id=data['id'],y=data['y'],date=dates,input_key=keys,**split)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rows=[]
    for label in plan['representations']:
        model=None
        if label=='public_refined':
            runner.legacy.CLASSES=[str(i) for i in range(20)];runner.legacy.CHECKPOINT=public
            config=dict(model='M2',seed=42,tap='refined',drop=None);model=teacher_lab.make_model(config,pretrained=True).to('cuda').eval()
        elif label=='teacher_1000ms':
            run=Path(ref['run_dir']);model,config,record=g.load_run(run.parents[2],run,'cuda');assert record['checkpoint_sha256']==ref['checkpoint_sha256']
        if model is not None:model.requires_grad_(False);before=s.parameter_digest(model)
        x=clipped.reshape(len(clipped),-1) if model is None else features(model,data['X_1s'],config)[0]
        val=split['validation']
        for pool in plan['train_pools']:
            train=split[pool];params,iterations=fit_head(x[train],data['y'][train]);prob=probabilities(x[val],params);pred=prob.argmax(1)
            directory=out/(label+'_'+pool);directory.mkdir()
            np.savez_compressed(directory/'head.npz',**params)
            np.savez_compressed(directory/'predictions.npz',id=data['id'][val],y=data['y'][val],pred=pred,probability=prob)
            row=dict(representation=label,training_dates=pool,iterations=iterations,metrics=metrics(data['y'][val],pred),
                artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
            runner.atomic_json(directory/'metrics.json',row);rows.append(row);print('UCDAVIS_MATCHED_DATE_RESULT',json.dumps(row),flush=True)
        if model is not None:assert s.parameter_digest(model)==before
        del x,model;torch.cuda.empty_cache()
    assert runner.legacy.digest(public)==teacher_lab.PUBLIC_SHA256 and runner.legacy.digest(Path(ref['run_dir'])/'best.pt')==ref['checkpoint_sha256']
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,new_linear_fits=6,neural_fits=0,external_evaluations=0))
    print('UCDAVIS_MATCHED_DATES_COMPLETE',len(rows),flush=True)


def self_check():
    y=np.repeat(np.arange(5),600);dates=np.tile(np.repeat(['2018-04-02','2018-04-03'],300),5)
    keys=np.array([f'{label}:{i%300}' for label in range(5) for i in range(600)])
    result=cohorts(y,dates,keys);again=cohorts(y,dates,keys)
    assert all(np.array_equal(result[k],again[k]) for k in result)
    assert set(keys[result['same_dates']])&set(keys[result['different_dates']])
    print('PASS: balanced640-row cohorts, exact-input exclusion acrossdates, date separation and deterministic selection')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
