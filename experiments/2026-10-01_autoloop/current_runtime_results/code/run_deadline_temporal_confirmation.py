"""Seed43/44 confirmation of the immutable seed42 temporal-mixture pilot."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import runner
import teacher_lab as t
import generalization_lab as g
import run_teacher_outlier_exposure as oe
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_deadline_teacher_adaptation import training_tensors
from run_deadline_latency_budget import cropped
from run_deadline_teacher_ensemble import ANCHORS,evaluate_scores
from run_deadline_score_probe import ranking_scores
from run_monthly_open_set import input_keys
from run_quic22_week47 import evaluate_quic22
from run_quic22_teacher_input_crossover import COHORTS

READ=lambda p:json.loads(Path(p).read_text())
NAME='Deadline_temporal50_1000ms'
INITIALS={43:'195ba341e5611fd4cca4d95c36def294c92185514aecb6f1b0cd6896ffcbe60f',44:'33f680c7bddafb05b8ffd2726d66a5ac6352b1949c5571d91781bfea68a2e11b'}


def baseline_grid(rows):
    lookup={(r['cohort'],r['deadline_ms']):r for r in rows}
    assert len(rows)==len(lookup)==8 and set(lookup)=={(c,d) for c in COHORTS for d in [500,1000]}
    return lookup


def main(root,seed):
    assert seed in INITIALS;initial_sha=INITIALS[seed]
    root=root.resolve();work=root/f'deadline_temporal_data/seed{seed}';out=root/f'deadline_temporal_mixture_seed_confirmation/seed{seed}';out.mkdir(parents=True,exist_ok=False)
    rp=root/f'deadline_temporal_mixture_seed{seed}_references.json';refs=READ(rp)
    for name,sha in refs['files'].items():assert runner.legacy.digest(root/name)==sha,name
    previous=READ(root/f'deadline_teacher_seed_confirmation/seed{seed}/summary.json');old=next(r for r in previous['training'] if r['config']['name']=='Deadline_teacher_1000ms')
    assert old['record']['checkpoint_sha256']==ANCHORS[seed]
    checkpoint=root/f'scaled_size_mixture/seed{seed}/mix25/runs/seed{seed}_n5000/OE_teacher_uniform01/best.pt'
    assert runner.legacy.digest(checkpoint)==old['config']['continuation_checkpoint_sha256']==initial_sha
    manifest=READ(work/'data_manifest.json');runner.legacy.CLASSES=manifest['classes'];raw=read_npz(work/f'train_seed{seed}.npz');val=read_npz(work/'validation.npz')
    for name,sha in manifest['artifacts'].items():assert runner.legacy.digest(work/name)==sha
    assert manifest['seed']==seed
    assert manifest['january_retained_inputs_exact'] and manifest['historical_overlap_with_exclusions']==0
    assert manifest['downstream']['total_train']==100000 and manifest['downstream']['january_per_class']==manifest['downstream']['historical_per_class']==2500
    assert len(raw['id'])==len(np.unique(raw['id']))==100000 and np.array_equal(np.bincount(raw['y']),[5000]*20)
    assert np.char.startswith(raw['date'],'202501').sum()==50000 and np.char.startswith(raw['date'],'2024').sum()==50000
    assert len(val['id'])==4000 and np.char.startswith(val['date'],'202502').all()
    nd=read_npz(root/'rejector_data/january_rejector_train.npz');outside=nd['y']<0;negative=nd['X'][outside]
    assert len(negative)==10000 and np.char.startswith(nd['date'][outside],'202501').all()
    assert not np.intersect1d(raw['id'],val['id']).size and all(not np.intersect1d(nd['id'][outside],a['id']).size for a in [raw,val])
    config=t.settings(dict(old['config'],name=NAME))
    assert {k:v for k,v in config.items() if k!='name'}=={k:v for k,v in old['config'].items() if k!='name'}
    assert config['train_input']==config['selection_input']=='1000ms' and config['max_epochs']==20 and config['lr']==.0001 and config['batch']==256 and config['oe_weight']==.1 and config['bn_freeze']
    baselines=baseline_grid(refs['baselines']);identity=dict(refs['files']);identity[str(Path(__file__).relative_to(root))]=runner.legacy.digest(__file__)
    plan=dict(seed=seed,config=config,source_and_data_sha256=identity,reference_sha256=runner.legacy.digest(rp),cohort_sha256=COHORTS,baseline_checkpoint_sha256=ANCHORS[seed],initial_checkpoint_sha256=initial_sha,
        new_neural_fits=1,new_scalar_temperature_fits=2,new_test_forwards=8,validation_forwards_after_fit=2,
        protocol='One20epoch1s continuation with unchanged OE training code, initialization, optimizer and RNG streams. Replace50k Januaryknown rows with50k June-Dec2024 knownrows; keep25percent SIZE-mixture andJanuary10k outside. February1s macroF1 selects epoch, CE tiebreak. Each evaluationdeadline uses matchingFebruary-only temperature and known10thquantile thresholds forMSP/entropy.',
        limitations=['Sharedinitialteacher already sawJanuary100k; historical50k adds unique labeled access. Samecontinuation rows/steps is not total-label-budget equality.','Fixed confirmation of seed42pilot on alreadyobserved CESNETcohorts. June-Dec historicalmonths are now trainingexposed; not used as evaluation. QUIC22 is reverseperiod, not independentnetwork.','MSP baseline available for all8conditions. Entropy baseline reused where already saved: all500ms; 1s entropy baseline unavailable for these seeds.','Outside categories may be exposed bypublicpretraining/OE; exactnegative-input exclusion doesnot remove near duplicates. Matchedretention uses evaluationlabels for diagnosis, not deployedthreshold selection.'])
    runner.atomic_json(out/'plan.json',plan);assert not runner.output_dir(work,config).exists()
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    runner.atomic_json(out/'progress.json',dict(status='training'))
    initial=torch.load(checkpoint,weights_only=True,map_location='cpu');tensors=training_tensors(raw,val,negative,'1000ms','cuda')
    record=oe.train(work,config,initial,tensors,identity);del tensors
    assert record['initial_sha256']==old['record']['initial_sha256'] and record['epochs_run']==20 and record['bn_buffers_unchanged']
    record['selection']='Highest February1s macroF1 among20epochs, CE tiebreak; no evaluation selection'
    run=runner.output_dir(work,config);runner.atomic_json(run/'metrics.json',record)
    model,loaded,_=g.load_run(work,run,'cuda');assert loaded==config;model.requires_grad_(False);before=parameter_digest(model)
    calibrations={};artifacts={}
    for deadline in [500,1000]:
        logits=g.scores(model,cropped(val['X'],deadline),config,'cuda');pred=logits.argmax(1).numpy();metrics=runner.metrics(val['y'],pred)
        if deadline==1000:assert metrics['confusion_matrix']==record['val']['confusion_matrix']
        temperature,cal=g.temperature_fit(logits,val['y']);values=ranking_scores(logits,temperature);thresholds={m:float(np.quantile(values[m],.1,method='lower')) for m in ['msp','entropy']}
        cal.update(temperature=temperature,thresholds=thresholds,known_retention={m:float((values[m]>=th).mean()) for m,th in thresholds.items()},metrics=metrics,fit_split=f'February known4000, {deadline}ms only')
        calibrations[str(deadline)]=cal;path=out/f'validation_{deadline}.npz';np.savez_compressed(path,id=val['id'],y=val['y'],pred=pred,logits=logits.numpy(),msp=values['msp'],entropy=values['entropy']);artifacts[path.name]=runner.legacy.digest(path)
    runner.atomic_json(out/'calibrations.json',calibrations)
    keys=input_keys(cropped(negative,1000));development=np.concatenate([raw['id'],val['id'],nd['id'][outside]])
    names=READ(root/'evaluation/open_set_manifest.json');assert names['classes']==manifest['classes'];oldcodes=READ(root/'cross_period_quic22/cohort_manifest.json')['policy']['app_codes'];rows=[]
    for cohort,sha in COHORTS.items():
        is_old=cohort=='QUIC22_Week47';path=root/'cross_period_quic22/cohort_raw.npz' if is_old else root/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(path)==sha;data=read_npz(path)
        assert len(data['id'])==len(np.unique(data['id']))==200000 and not np.intersect1d(data['id'],development).size
        for deadline in [500,1000]:
            runner.atomic_json(out/'progress.json',dict(status='evaluating',cohort=cohort,deadline_ms=deadline,completed=len(rows)))
            x=cropped(data['X'],deadline);logits=g.scores(model,x,config,'cuda');pred=logits.argmax(1).numpy();cal=calibrations[str(deadline)];values=ranking_scores(logits,cal['temperature'])
            masks=dict(all=np.ones(len(pred),bool),without_exact_negative_training_inputs=~np.isin(input_keys(x),keys));groups={}
            for method in ['msp','entropy']:
                if is_old:groups[method]={name:evaluate_quic22({k:data[k][mask] for k in ['y','app']},pred[mask],values[method][mask],cal['thresholds'][method],oldcodes)['all'] for name,mask in masks.items()}
                else:groups[method]=evaluate_scores(data,pred,values[method],cal['thresholds'][method],names['app_names'],masks)
            baseline=baselines[cohort,deadline];assert groups['msp']['all']['metrics']['natural']['support']==baseline['groups']['msp']['metrics']['natural']['support']
            assert groups['msp']['all']['metrics']==groups['entropy']['all']['metrics']
            path=out/f'{cohort}_{deadline}_predictions.npz';np.savez_compressed(path,id=data['id'],y=data['y'],pred=pred,logits=logits.numpy(),msp=values['msp'],entropy=values['entropy']);artifacts[path.name]=runner.legacy.digest(path)
            row=dict(cohort=cohort,deadline_ms=deadline,data_sha256=sha,groups=groups,baseline=baseline,predictions_sha256=artifacts[path.name]);rows.append(row)
            runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,record=record,run_dir=str(run),calibrations=calibrations,rows=rows,artifacts=artifacts))
            a=groups['msp']['all'];print('TEMPORAL_DEADLINE_RESULT',json.dumps(dict(cohort=cohort,deadline_ms=deadline,f1=a['metrics']['natural']['macro_f1'],baseline_f1=baseline['groups']['msp']['metrics']['natural']['macro_f1'],named_far90=next(q['named_false_accept'] for q in a['matched'] if q['target_known_retention']==.9))),flush=True)
    assert len(rows)==8 and parameter_digest(model)==before and runner.legacy.digest(checkpoint)==initial_sha
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,record=record,run_dir=str(run),calibrations=calibrations,rows=rows,artifacts=artifacts,parameters_unchanged_during_evaluation=True))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=8,epochs=20));print('TEMPORAL_DEADLINE_COMPLETE',seed,record['selected_epoch'],flush=True)


def self_check():
    rows=[dict(cohort=c,deadline_ms=d,marker=f'{c}/{d}') for c in COHORTS for d in [500,1000]];lookup=baseline_grid(rows)
    assert lookup['202503',500]['marker']=='202503/500' and lookup['QUIC22_Week47',1000]['marker']=='QUIC22_Week47/1000'
    try:baseline_grid(rows[:-1]+[rows[0]])
    except AssertionError:pass
    else:raise AssertionError('Missing or duplicated paired baseline accepted')
    print('PASS: complete and unique four-cohort/two-deadline baseline grid')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--seed',type=int,choices=[43,44]);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root and a.seed:main(a.root,a.seed)
    else:p.error('--root and --seed required')
