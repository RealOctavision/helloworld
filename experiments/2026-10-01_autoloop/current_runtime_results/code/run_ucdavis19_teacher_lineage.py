"""Frozen intermediate teacher checkpoints on the established matched-date cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
import student_lab as s
from run_frozen_rejector import features,read_npz
from run_ucdavis19_probe import fit_head,probabilities,metrics


def main(root):
    root=root.resolve();parent=root/'ucdavis19_matched_dates';out=root/'ucdavis19_teacher_lineage'
    prior=json.loads((parent/'summary.json').read_text());assert prior['status']=='stage_complete'
    refs=json.loads((root/'ucdavis19_lineage_references.json').read_text())
    assert [r['name'] for r in refs]==['Scaled_SIZE_mix25','OE_teacher_control','OE_teacher_uniform01','Deadline_teacher_full']
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==prior['plan']['input_sha256']
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==prior['plan']['source_sha256']
    raw=read_npz(root/'ucdavis19/inputs.npz');mask=raw['partition']=='pretraining';data={k:v[mask] for k,v in raw.items()};del raw
    split=read_npz(parent/'split.npz');assert np.array_equal(split['id'],data['id']) and np.array_equal(split['y'],data['y'])
    for ref in refs:assert runner.legacy.digest(root/ref['run_dir']/'best.pt')==ref['checkpoint_sha256']
    out.mkdir(exist_ok=False)
    plan=dict(references=refs,input_sha256=prior['plan']['input_sha256'],split_sha256=runner.legacy.digest(parent/'split.npz'),
        references_sha256=runner.legacy.digest(root/'ucdavis19_lineage_references.json'),driver_sha256=runner.legacy.digest(__file__),
        protocol='Four pre-existing intermediate teacher checkpoints, frozen. Same matched640-row balanced train pools and fixed640-row1s validation as public/random/finalteacher controls; eight fresh C1 linear heads. No human/script evaluation or neural fitting.',
        limitations='Stage checkpoints were independently selected by original February validation at different epochs. This diagnoses the checkpoint lineage under that selection policy; it does not isolate a loss term or crop as the sole cause. UCDAVIS19 outcomes are already observed, one fixed cohort/order.')
    runner.atomic_json(out/'plan.json',plan);np.savez_compressed(out/'split.npz',**split)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rows=[];val=split['validation']
    for ref in refs:
        run=root/ref['run_dir'];model,config,record=g.load_run(run.parents[2],run,'cuda');model.requires_grad_(False)
        assert record['checkpoint_sha256']==ref['checkpoint_sha256'];before=s.parameter_digest(model)
        x,_=features(model,data['X_1s'],config);assert x.shape==(6439,448)
        for pool in ['same_dates','different_dates']:
            train=split[pool];assert len(train)==len(val)==640
            assert not set(split['input_key'][train])&set(split['input_key'][val])
            params,iterations=fit_head(x[train],data['y'][train]);prob=probabilities(x[val],params);pred=prob.argmax(1)
            directory=out/(ref['name']+'_'+pool);directory.mkdir();np.savez_compressed(directory/'head.npz',**params)
            np.savez_compressed(directory/'predictions.npz',id=data['id'][val],y=data['y'][val],pred=pred,probability=prob)
            row=dict(representation=ref['name'],training_dates=pool,iterations=iterations,metrics=metrics(data['y'][val],pred),
                checkpoint_sha256=ref['checkpoint_sha256'],selected_epoch=ref['selected_epoch'],artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
            runner.atomic_json(directory/'metrics.json',row);rows.append(row);print('UCDAVIS_LINEAGE_RESULT',json.dumps(row),flush=True)
        assert s.parameter_digest(model)==before and runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
        del x,model;torch.cuda.empty_cache()
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,new_linear_fits=8,neural_fits=0,external_evaluations=0))
    print('UCDAVIS_TEACHER_LINEAGE_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
