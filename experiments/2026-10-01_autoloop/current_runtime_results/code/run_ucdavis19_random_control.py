"""Random frozen CNN control on the exact completed matched-date cohorts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab
import student_lab as s
from run_frozen_rejector import features,read_npz
from run_ucdavis19_probe import fit_head,probabilities,metrics


def main(root):
    root=root.resolve();parent=root/'ucdavis19_matched_dates';out=root/'ucdavis19_random_control'
    prior=json.loads((parent/'summary.json').read_text());assert prior['status']=='stage_complete' and prior['new_linear_fits']==6
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==prior['plan']['input_sha256']
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==prior['plan']['source_sha256']
    raw=read_npz(root/'ucdavis19/inputs.npz');mask=raw['partition']=='pretraining';data={k:v[mask] for k,v in raw.items()};del raw
    split=read_npz(parent/'split.npz');assert np.array_equal(split['id'],data['id']) and np.array_equal(split['y'],data['y'])
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    runner.legacy.CLASSES=[str(i) for i in range(20)];config=dict(model='M1',seed=42,tap='refined',drop=None)
    model=teacher_lab.make_model(config,pretrained=False).to('cuda').eval();model.requires_grad_(False)
    before=s.parameter_digest(model);assert model.backbone.classifier.in_features==448
    out.mkdir(exist_ok=False)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'frozen_random_backbone.pt')
    runner.atomic_json(out/'plan.json',dict(config=config,frozen_initial_state_sha256=before,parameters=sum(p.numel() for p in model.parameters()),
        frozen_checkpoint_sha256=runner.legacy.digest(out/'frozen_random_backbone.pt'),torch_version=torch.__version__,
        parent_summary_sha256=runner.legacy.digest(parent/'summary.json'),split_sha256=runner.legacy.digest(parent/'split.npz'),input_sha256=prior['plan']['input_sha256'],
        source_sha256={p.name:runner.legacy.digest(p) for p in [Path(__file__),Path(teacher_lab.__file__),Path(runner.legacy.__file__)]},
        protocol='Same constructor/refined448D tap as public teacher control, seed42, without loading pretrained weights. Frozen network and unused20class head; fit only new five-class linear heads with existing C1/scaler. Reuse exact640-row train pools and640-row evaluation IDs. No human/script evaluation.',
        limitation='Adaptive single random initialization control. This is not supervised scratch CNN training or a new pretrained model.'))
    np.savez_compressed(out/'split.npz',**split)
    x,_=features(model,data['X_1s'],config);assert x.shape==(6439,448)
    rows=[];val=split['validation']
    for pool in ['same_dates','different_dates']:
        train=split[pool];assert len(train)==len(val)==640
        assert not set(split['input_key'][train])&set(split['input_key'][val])
        params,iterations=fit_head(x[train],data['y'][train]);prob=probabilities(x[val],params);pred=prob.argmax(1)
        directory=out/pool;directory.mkdir();np.savez_compressed(directory/'head.npz',**params)
        np.savez_compressed(directory/'predictions.npz',id=data['id'][val],y=data['y'][val],pred=pred,probability=prob)
        row=dict(representation='random_refined',training_dates=pool,iterations=iterations,metrics=metrics(data['y'][val],pred),
            artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
        runner.atomic_json(directory/'metrics.json',row);rows.append(row);print('UCDAVIS_RANDOM_RESULT',json.dumps(row),flush=True)
    assert s.parameter_digest(model)==before
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',rows=rows,new_linear_fits=2,neural_fits=0,external_evaluations=0))
    print('UCDAVIS_RANDOM_CONTROL_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
