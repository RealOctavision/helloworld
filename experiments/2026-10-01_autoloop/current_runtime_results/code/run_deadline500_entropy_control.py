"""Fixed entropy control for the three existing 1s-trained teachers at 500ms."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_deadline_latency_budget import cropped
from run_deadline_teacher_ensemble import ANCHORS,NAME,VALIDATION_SHA,evaluate_scores
from run_deadline_score_probe import ranking_scores
from run_quic22_week47 import evaluate_quic22
from run_frozen_rejector import read_npz
from run_teacher_outlier_exposure import MONTH_HASHES

READ=lambda p:json.loads(Path(p).read_text())
OLD_SHA='f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'


def main(root):
    root=root.resolve();out=root/'deadline500_entropy_control';out.mkdir(exist_ok=False)
    plan=dict(seeds=[42,43,44],checkpoints=ANCHORS,new_model_fits=0,new_temperature_fits=0,new_test_forwards=12,new_validation_forwards=3,new_entropy_thresholds=3,
        protocol='Unchanged 1s-trained teachers with inclusive500ms input; original February500ms temperatures. Require exact original MSP/prediction replay. Entropy uses same ranking_scores and February known10th quantile as direct500ms teachers. All four cohorts reported, no evaluation-label threshold/model selection.',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,g.__file__,__import__('run_deadline_latency_budget').__file__,__import__('run_deadline_score_probe').__file__,__import__('run_deadline_teacher_ensemble').__file__,__import__('run_quic22_week47').__file__]},
        limitations=['Repeated observed CESNET cohorts, same-network2022 reverse-period and shared pretraining/validation/negativepool; not independent generalization.','Outside categories may be pretraining/OE exposed.','Matched-retention uses evaluation labels for diagnosis; deployment thresholds are February-only.'])
    runner.atomic_json(out/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    valpath=root/'scaled_size_mixture/seed42/mix25/validation.npz';assert runner.legacy.digest(valpath)==VALIDATION_SHA
    val=read_npz(valpath);assert len(val['y'])==4000 and np.char.startswith(val['date'],'202502').all()
    names=READ(root/'evaluation/open_set_manifest.json');oldcodes=READ(root/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes'];results={}
    for seed in [42,43,44]:
        folder=out/f'seed{seed}';folder.mkdir();work=root/f'scaled_size_mixture/seed{seed}/mix25';run=work/f'runs/seed{seed}_n5000'/NAME
        prior=root/'deadline_latency_budget' if seed==42 else root/f'deadline_latency_seed_confirmation/seed{seed}'
        baseline=READ(prior/'summary.json');assert baseline['status']=='stage_complete' and baseline['plan']['checkpoint_sha256']==ANCHORS[seed]
        model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False);initial=parameter_digest(model)
        assert record['checkpoint_sha256']==ANCHORS[seed] and config['seed']==seed and runner.legacy.CLASSES==names['classes']
        temperature=baseline['calibrations']['500']['temperature']
        vp=prior/'validation_500.npz';assert runner.legacy.digest(vp)==baseline['validation_artifacts']['validation_500.npz'];expected=read_npz(vp)
        logits=g.scores(model,cropped(val['X'],500),config,'cuda');pred=logits.argmax(1).numpy();values=ranking_scores(logits,temperature)
        assert all(np.array_equal(expected[k],val[k]) for k in ['id','y']) and np.array_equal(pred,expected['pred']) and np.array_equal(values['msp'],expected['confidence'])
        thresholds={k:float(np.quantile(values[k],.1,method='lower')) for k in ['msp','entropy']}
        assert thresholds['msp']==baseline['calibrations']['500']['rejection_threshold']
        calibration=dict(temperature=temperature,thresholds=thresholds,known_retention={k:float((values[k]>=v).mean()) for k,v in thresholds.items()},original_validation_replay_exact=True)
        np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],pred=pred,logits=logits.numpy(),msp=values['msp'],entropy=values['entropy'])
        rows=[]
        for cohort,sha in {**MONTH_HASHES,'QUIC22_Week47':OLD_SHA}.items():
            old=cohort=='QUIC22_Week47';path=root/'cross_period_quic22/cohort_raw.npz' if old else root/f'evaluation/open_set_{cohort}.npz'
            assert runner.legacy.digest(path)==sha;data=read_npz(path)
            assert len(data['id'])==len(np.unique(data['id']))==200000 and not np.intersect1d(data['id'],val['id']).size
            if old:
                directory=root/'deadline_staged_quic22' if seed==42 else root/f'deadline_staged_quic22_seed_confirmation/seed{seed}'
                ref=next(r for r in READ(directory/'summary.json')['rows'] if r['label']=='500');oldpath=directory/'500_predictions.npz'
            else:
                ref=next(r for r in baseline['rows'] if r['month']==cohort and r['deadline_ms']==500);oldpath=root/ref['predictions_path']
            assert runner.legacy.digest(oldpath)==ref['predictions_sha256'];expected=read_npz(oldpath)
            logits=g.scores(model,cropped(data['X'],500),config,'cuda');pred=logits.argmax(1).numpy();values=ranking_scores(logits,temperature)
            assert all(np.array_equal(expected[k],data[k]) for k in ['id','y']) and np.array_equal(pred,expected['pred']) and np.array_equal(values['msp'],expected['confidence'])
            groups={}
            for method in ['msp','entropy']:
                if old:groups[method]=evaluate_quic22(data,pred,values[method],thresholds[method],oldcodes)
                else:groups[method]=evaluate_scores(data,pred,values[method],thresholds[method],names['app_names'],dict(all=np.ones(len(pred),bool)))
            assert groups['msp']['all']==ref['groups']['all']
            assert groups['msp']['all']['metrics']==groups['entropy']['all']['metrics']
            path=folder/(cohort+'_predictions.npz');np.savez_compressed(path,id=data['id'],y=data['y'],pred=pred,logits=logits.numpy(),msp=values['msp'],entropy=values['entropy'])
            rows.append(dict(cohort=cohort,groups=groups,msp_replay_exact=True,predictions_sha256=runner.legacy.digest(path),baseline_predictions_sha256=ref['predictions_sha256']))
            print('ENTROPY500_CONTROL',seed,cohort,json.dumps({k:dict(fixed_named_far=v['all']['breakdown']['named_unknown_apps']['accept_rate'],far90=next(x['named_false_accept'] for x in v['all']['matched'] if x['target_known_retention']==.9)) for k,v in groups.items()}),flush=True)
        assert parameter_digest(model)==initial
        result=dict(status='stage_complete',seed=seed,checkpoint_sha256=ANCHORS[seed],calibration=calibration,rows=rows,parameters_unchanged=True,validation_sha256=runner.legacy.digest(folder/'validation_predictions.npz'))
        runner.atomic_json(folder/'summary.json',result);results[str(seed)]=result
        del model;torch.cuda.empty_cache()
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,seeds=results))
    print('ENTROPY500_CONTROL_COMPLETE',len(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);a=p.parse_args();main(a.root)
