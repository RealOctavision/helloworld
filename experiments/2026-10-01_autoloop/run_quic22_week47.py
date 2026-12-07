"""Five predeclared checkpoints on one frozen QUIC22 cohort, without fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
import student_lab as s
import student_selective_encoding as selective
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_deadline_score_probe import ranking_scores
from run_deadline_teacher_ensemble import evaluate_scores

READ=lambda p:json.loads(Path(p).read_text())
BACKGROUND={0:0,109:51,110:52}


def evaluate_quic22(data,pred,score,threshold,app_codes):
    # Reuse frozen metric helpers while isolating their QUICEXT25 enum convention.
    aliases={code:BACKGROUND.get(code,code+1000) for code in app_codes.values()}
    names={str(aliases[code]):name for name,code in app_codes.items()}
    mapped={**data,'app':np.array([aliases[int(code)] for code in data['app']],dtype=np.int16)}
    groups=evaluate_scores(mapped,pred,score,threshold,names,{'all':np.ones(len(pred),bool)})
    inverse={str(value):str(key) for key,value in aliases.items()}
    groups['all']['breakdown']['per_unknown_app']={inverse[code]:row for code,row in groups['all']['breakdown']['per_unknown_app'].items()}
    return groups


def main(root):
    root=root.resolve();out=root/'cross_period_quic22';references=READ(out/'references.json');manifest=READ(out/'cohort_manifest.json')
    assert manifest['status']=='stage_complete' and len(references['models'])==5
    assert runner.legacy.digest(out/'policy.json')==references['policy_sha256']
    assert manifest['policy']==READ(out/'policy.json')
    for name,sha in references['source_sha256'].items():assert runner.legacy.digest(root/'code'/name)==sha,name
    data_path=out/'cohort_raw.npz';assert runner.legacy.digest(data_path)==manifest['cohort_sha256']
    data=read_npz(data_path);assert len(data['id'])==len(np.unique(data['id']))==200000
    assert np.char.startswith(data['id'],'CESNET-QUIC22:').all()
    assert ((data['date']>='20221121')&(data['date']<='20221127')).all()
    assert (data['y']>=0).sum()==(data['y']<0).sum()==100000
    assert np.bincount(data['y'][data['y']>=0],minlength=20).sum()==100000
    data['X'],changed=crop(data['X']);plan=dict(references=references,cohort_sha256=manifest['cohort_sha256'],
        new_fits=0,model_conditions=5,score_evaluations=10,input='Raw cumulative IPT inclusive1000ms crop before unchanged clipping',
        changed_input_rows=int(changed.sum()),known_class_support=manifest['known_class_support'],
        protocol='All five base-order checkpoints fixed before cohort access. Original February2025 temperatures and MSP thresholds. Entropy threshold from original cropped February validation only.',
        score='MSP and normalized negative entropy; higher means accepted. Matched-retention points use evaluation labels for diagnosis only.',
        background_source_codes=[0,109,110],metric_adapter='Only internal metric calls map background codes to 0/51/52 and all other codes to source_code+1000. Saved predictions and per-app output retain original QUIC22 codes.',
        limitations=['Same CESNET organization reverse-time diagnostic, not independent network validation.',
            'Published Week47 partition additionally restricted to literal TIME_FIRST dates20221121..20221127. Source timestamps have no timezone marker.',
            'Week46 is the reported pretraining/training/selection period. Raw pretraining IDs unavailable: no exact pretraining overlap audit.',
            'Exact official app-name matching does not prove identical SNI labeling rules across datasets.',
            'Artificial50/50 known/outside prevalence; raw dataset was already service-sampled by publisher.',
            'Outside-head services may be pretraining-exposed. No novelty or deployment accuracy claim.'],
        driver_sha256=runner.legacy.digest(__file__))
    if (out/'evaluation_plan.json').exists():assert READ(out/'evaluation_plan.json')==plan
    else:runner.atomic_json(out/'evaluation_plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rows=[]
    with selective.enabled():
        for ref in references['models']:
            runner.atomic_json(out/'evaluation_progress.json',dict(status='evaluating',model=ref['label'],completed=len(rows)))
            run=Path(ref['run_dir']);work=run.parents[2];assert runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
            model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False);before=s.parameter_digest(model)
            assert runner.legacy.CLASSES==manifest['policy']['classes'] and record['checkpoint_sha256']==ref['checkpoint_sha256']
            val_path=work/'validation.npz';assert runner.legacy.digest(val_path)==ref['validation_sha256']
            val=read_npz(val_path);val['X']=crop(val['X'])[0]
            logits=g.scores(model,val['X'],config,'cuda');prediction=logits.argmax(1).numpy()
            previous_path=run/'validation_predictions.npz';assert runner.legacy.digest(previous_path)==ref['validation_predictions_sha256']
            previous=read_npz(previous_path);assert np.array_equal(previous['y'],val['y']) and np.array_equal(previous['pred'],prediction)
            temperature=ref['calibration']['temperature'];values=ranking_scores(logits,temperature)
            thresholds={name:float(np.quantile(values[name],.1,method='lower')) for name in ['msp','entropy']}
            assert thresholds['msp']==ref['calibration']['rejection_threshold']
            directory=out/ref['label'];directory.mkdir(exist_ok=True)
            np.savez_compressed(directory/'validation_scores.npz',id=val['id'],y=val['y'],pred=prediction,msp=values['msp'],entropy=values['entropy'])
            calibration=dict(temperature=temperature,thresholds=thresholds,validation_prediction_replay_exact=True,
                original_msp_threshold_exact=True,source_sha256=ref['validation_sha256'])
            runner.atomic_json(directory/'calibration.json',calibration)
            logits=g.scores(model,data['X'],config,'cuda');prediction=logits.argmax(1).numpy();values=ranking_scores(logits,temperature)
            groups={name:evaluate_quic22(data,prediction,values[name],thresholds[name],manifest['policy']['app_codes']) for name in ['msp','entropy']}
            assert groups['msp']['all']['metrics']==groups['entropy']['all']['metrics']
            np.savez_compressed(directory/'scores.npz',id=data['id'],source_id=data['source_id'],app=data['app'],y=data['y'],pred=prediction,msp=values['msp'],entropy=values['entropy'])
            assert s.parameter_digest(model)==before and runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
            row=dict(label=ref['label'],checkpoint_sha256=ref['checkpoint_sha256'],calibration=calibration,groups=groups,
                scores_sha256=runner.legacy.digest(directory/'scores.npz'),validation_scores_sha256=runner.legacy.digest(directory/'validation_scores.npz'))
            runner.atomic_json(directory/'metrics.json',row);rows.append(row)
            runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,rows=rows))
            print('QUIC22_MODEL_RESULT',json.dumps(dict(label=ref['label'],f1=groups['msp']['all']['metrics']['natural']['macro_f1'],
                matched_far90={name:next(v['named_false_accept'] for v in groups[name]['all']['matched'] if v['target_known_retention']==.9) for name in groups})),flush=True)
            del model;torch.cuda.empty_cache()
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(out/'evaluation_progress.json',dict(status='stage_complete',model_conditions=5,score_evaluations=10))
    print('QUIC22_EVALUATION_COMPLETE',len(rows),flush=True)


def self_check():
    runner.legacy.CLASSES=[f'class{i}' for i in range(20)]
    y=np.array(list(range(20))+[-1]*6);app=np.array([1]*20+[0,109,110,51,52,106]);pred=np.maximum(y,0);scores=np.array([.9]*20+[.1,.9,.1,.9,.1,.9])
    names={'known':1,'default-background':0,'google-background':109,'facebook-background':110,'chess-com':51,'poe-ninja':52,'discord':106}
    actual=evaluate_quic22(dict(y=y,app=app),pred,scores,.5,names)['all']
    assert actual['breakdown']['background']['rows']==actual['breakdown']['named_unknown_apps']['rows']==3
    assert actual['breakdown']['background']['accept_rate']==1/3 and actual['breakdown']['named_unknown_apps']['accept_rate']==2/3
    assert set(actual['breakdown']['per_unknown_app'])=={'0','109','110','51','52','106'}
    assert actual['breakdown']['per_unknown_app']['51']['name']=='chess-com'
    assert actual['metrics']['natural']['macro_f1']==1
    print('PASS: QUIC22 background enum, named51/52 preserved, source-code readout and unchanged known metrics')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
