"""No-fit input/head crossover to explain the completed UCDAVIS19 probe."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab
import generalization_lab as g
import student_lab as s
import student_selective_encoding as selective
from run_frozen_rejector import features,read_npz
from run_ucdavis19_probe import probabilities,metrics


def main(root):
    root=root.resolve();source=root/'ucdavis19_probe';out=root/'ucdavis19_crossover'
    summary=json.loads((source/'summary.json').read_text());plan=summary['plan'];assert summary['status']=='stage_complete'
    assert runner.legacy.digest(root/'code/run_ucdavis19_probe.py')==plan['sources']['run_ucdavis19_probe.py']
    assert runner.legacy.digest(root/'ucdavis19/inputs.npz')==plan['input_sha256']
    raw=read_npz(root/'ucdavis19/inputs.npz');mask=raw['partition']!='pretraining';data={k:v[mask] for k,v in raw.items()};del raw
    changed=np.any(data['X_prefix']!=data['X_1s'],axis=(1,2));assert len(changed)==233
    out.mkdir(exist_ok=False)
    runner.atomic_json(out/'plan.json',dict(new_fits=0,head_source_sha256=runner.legacy.digest(source/'summary.json'),driver_sha256=runner.legacy.digest(__file__),
        policy='Evaluate both previously fitted heads on both test inputs. Replay original diagonal predictions before accepting results; hold all neural and head parameters fixed. Diagnose input truncation vs fitted-head differences, not another held-out selection.',
        evaluation_status='Both small author partitions already observed by initial10head probe.',changed_rows={p:int(changed[data['partition']==p].sum()) for p in np.unique(data['partition'])}))
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rows=[]
    with selective.enabled():
        for label in plan['representations']:
            model=None
            if label=='public_refined':
                runner.legacy.CLASSES=[str(i) for i in range(20)]
                runner.legacy.CHECKPOINT=root/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
                assert runner.legacy.digest(runner.legacy.CHECKPOINT)==plan['public_checkpoint_sha256']
                config=dict(model='M2',seed=42,tap='refined',drop=None);model=teacher_lab.make_model(config,pretrained=True).to('cuda').eval()
            elif label!='raw_linear':
                ref=next(r for r in plan['models'] if r['label']==label);run=Path(ref['run_dir'])
                model,config,record=g.load_run(run.parents[2],run,'cuda');assert record['checkpoint_sha256']==ref['checkpoint_sha256']
            if model is not None:model.requires_grad_(False);before=s.parameter_digest(model)
            for input_mode in plan['inputs']:
                x=runner.clip(data[input_mode]).reshape(len(data['y']),-1) if model is None else features(model,data[input_mode],config)[0]
                for head_mode in plan['inputs']:
                    previous=next(r for r in summary['rows'] if r['representation']==label and r['input']==head_mode)
                    directory=source/(label+'_'+head_mode)
                    for name,sha in previous['artifacts'].items():assert runner.legacy.digest(directory/name)==sha
                    saved=read_npz(directory/'predictions.npz');assert np.array_equal(saved['id'],data['id']) and np.array_equal(saved['y'],data['y'])
                    prob=probabilities(x,read_npz(directory/'head.npz'));pred=prob.argmax(1)
                    replay=input_mode==head_mode
                    if replay:
                        np.testing.assert_allclose(prob,saved['probability'],atol=1e-4,rtol=1e-4)
                        np.testing.assert_array_equal(pred,saved['pred'])
                    groups={}
                    for partition in np.unique(data['partition']):
                        m=data['partition']==partition
                        groups[partition]={name:metrics(data['y'][group],pred[group]) for name,group in [('all',m),('truncated_input',m&changed),('unchanged_input',m&~changed)]}
                    path=out/(label+'_'+head_mode+'_on_'+input_mode+'.npz')
                    np.savez_compressed(path,id=data['id'],y=data['y'],partition=data['partition'],probability=prob,pred=pred,changed_input=changed)
                    row=dict(representation=label,head_input=head_mode,evaluation_input=input_mode,diagonal_replay_exact=replay,groups=groups,predictions_sha256=runner.legacy.digest(path))
                    rows.append(row);print('UCDAVIS_CROSSOVER_RESULT',json.dumps(row),flush=True)
                del x
            if model is not None:assert s.parameter_digest(model)==before
            del model;torch.cuda.empty_cache()
    assert len(rows)==20 and sum(r['diagonal_replay_exact'] for r in rows)==10
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',new_fits=0,rows=rows))
    print('UCDAVIS_CROSSOVER_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
