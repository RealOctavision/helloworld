"""Existing paired teachers crossed with stored-prefix/1s inputs; no fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped
from run_teacher_outlier_exposure import MONTH_HASHES

READ=lambda p:json.loads(Path(p).read_text())
MODELS=['Deadline_teacher_full','Deadline_teacher_1000ms']
COHORTS={**MONTH_HASHES,'QUIC22_Week47':'f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'}


def reference(root,study,seed,model,mode,cohort):
    if cohort=='QUIC22_Week47':
        if (model,mode)!=('Deadline_teacher_1000ms','1000ms'):return None
        folder=root/('deadline_staged_quic22' if seed==42 else f'deadline_staged_quic22_seed_confirmation/seed{seed}')
        r=next(r for r in READ(folder/'summary.json')['rows'] if r['label']=='1000')
        return folder/'1000_predictions.npz',r['predictions_sha256'],r['groups']['all']['metrics']['natural']
    matches=[r for r in study['rows'] if (r['label'],r['input_mode'],r['month'])==(model,mode,cohort)]
    if not matches:return None
    assert len(matches)==1;r=matches[0]
    folder=root/'deadline_teacher_adaptation'/model/mode/cohort if seed==42 else root/f'deadline_teacher_seed_confirmation/seed{seed}'/model/cohort
    return folder/'predictions.npz',r['predictions_sha256'],r['groups']['all']['metrics']['natural']


def input_pair(rows,full,limited,y,changed,seed,name,cohort,names):
    assert np.array_equal(full[~changed],limited[~changed]),(seed,name,cohort,'unchanged-input mismatch')
    full_metric=next(r['metrics'] for r in rows if (r['seed'],r['model'],r['input_mode'],r['cohort'])==(seed,name,'full',cohort))
    limited_metric=next(r['metrics'] for r in rows if (r['seed'],r['model'],r['input_mode'],r['cohort'])==(seed,name,'1000ms',cohort))
    return dict(seed=seed,model=name,cohort=cohort,f1_delta_1s_minus_full_pp=100*(limited_metric['macro_f1']-full_metric['macro_f1']),accuracy_delta_1s_minus_full_pp=100*(limited_metric['accuracy']-full_metric['accuracy']),
        changed_inputs=int(changed.sum()),changed_predictions=int((full!=limited).sum()),correct_to_wrong=int(((full==y)&(limited!=y)).sum()),wrong_to_correct=int(((full!=y)&(limited==y)).sum()),
        per_class=[dict(name=label,support=full_metric['support'][i],full_f1=full_metric['f1'][i],limited_f1=limited_metric['f1'][i]) for i,label in enumerate(names)])


def main(root):
    root=root.resolve();out=root/'quic22_teacher_input_crossover';out.mkdir(exist_ok=False)
    rp=root/'quic22_teacher_input_crossover_references.json';refs=READ(rp);assert refs['status']=='verified_local_reference'
    for name,sha in refs['files'].items():assert runner.legacy.digest(root/name)==sha,name
    first=READ(root/'deadline_teacher_adaptation/summary.json');extra=READ(root/'deadline_teacher_seed_confirmation/summary.json');studies={42:first,43:extra['seeds']['43'],44:extra['seeds']['44']}
    names=READ(root/'evaluation/open_set_manifest.json')['classes']
    plan=dict(seeds=[42,43,44],models=MODELS,inputs=['full','1000ms'],new_model_fits=0,new_temperature_fits=0,new_test_forwards=21,reused_conditions=27,total_conditions=48,known_rows_per_cohort=100000,
        reference_sha256=runner.legacy.digest(rp),cohort_sha256=COHORTS,
        protocol='Fixedpairedexisting teachers, sameinitialOE perseed. Evaluate onlyknown rows fromthe four fixedcohorts; fullstoredprefix means atmost30storedpackets, notunboundedflow. Original27conditions replayed fromverifiedpredictions, only21missingconditions forwarded. No checkpoint/threshold fitting or evaluation-based selection. Classificationonly; no open-set/rejection claim.',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,g.__file__,__import__('run_deadline_latency_budget').__file__,__import__('run_one_second_input').__file__]},
        limitations=['SameCESNETnetwork observedadaptivecohorts and2022reverseperiod. Three downstreamseeds sharepretraining/negativepool/validation.','Eachfull-vs1s inputcomparison holdscheckpointfixed. Bothtrainingarms use the same1sFebruaryvalidation selectionrule but selectdifferentepochs; trainingcomparison is the resultingpipeline, not a fixedepoch effect.','Known-only diagnostic. Fullstoredprefix neednotarrivebydeploymentdeadline; additionalpacketavailability is notfree.'])
    runner.atomic_json(out/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    datasets={};input_stats={};predictions={cohort:{} for cohort in COHORTS}
    for cohort,sha in COHORTS.items():
        path=root/'cross_period_quic22/cohort_raw.npz' if cohort=='QUIC22_Week47' else root/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(path)==sha;raw=read_npz(path);known=raw['y']>=0
        assert len(raw['id'])==len(np.unique(raw['id']))==200000 and known.sum()==100000
        d={k:raw[k][known] for k in ['id','y','X']};x1=cropped(d['X'],1000);changed=np.any(x1[:,1]!=d['X'][:,1],axis=1);d['changed']=changed;datasets[cohort]=d
        input_stats[cohort]=dict(known_rows=len(d['y']),changed_by_1s=int(changed.sum()),mean_packets_full=float((d['X'][:,1]!=0).sum(1).mean()),mean_packets_1s=float((x1[:,1]!=0).sum(1).mean()))
    rows=[];new_count=0;reused=0
    for seed,study in studies.items():
        assert study['status']=='stage_complete' and len({r['record']['initial_sha256'] for r in study['training']})==1
        assert all(r['config']['selection_input']=='1000ms' for r in study['training'])
        for name in MODELS:
            previous=next(r for r in study['training'] if r['config']['name']==name)
            run=root/Path(previous['run_dir']).relative_to('/content/quic_autoloop_20261001');work=run.parents[2]
            model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False);before=parameter_digest(model)
            assert runner.legacy.CLASSES==names and config==previous['config'] and record['checkpoint_sha256']==previous['record']['checkpoint_sha256']
            for cohort,d in datasets.items():
                for mode in ['full','1000ms']:
                    ref=reference(root,study,seed,name,mode,cohort)
                    if ref:
                        path,sha,expected_metrics=ref;assert str(path.relative_to(root)) in refs['files'] and runner.legacy.digest(path)==sha
                        old=read_npz(path);mask=old['y']>=0;assert all(np.array_equal(old[k][mask],d[k]) for k in ['id','y']);pred=old['pred'][mask]
                        metrics=runner.metrics(d['y'],pred);assert metrics==expected_metrics;reused+=1;source='verified_saved_predictions'
                    else:
                        raw=d['X'] if mode=='full' else cropped(d['X'],1000)
                        logits=g.scores(model,raw,config,'cuda');pred=logits.argmax(1).numpy();metrics=runner.metrics(d['y'],pred);del logits
                        new_count+=1;source='new_forward'
                    key=f'{seed}/{name}/{mode}';assert key not in predictions[cohort];predictions[cohort][key]=pred.astype(np.int16)
                    row=dict(seed=seed,model=name,input_mode=mode,cohort=cohort,checkpoint_sha256=record['checkpoint_sha256'],selected_epoch=record['selected_epoch'],source=source,metrics=metrics)
                    rows.append(row);runner.atomic_json(out/'progress.json',dict(status='evaluating',completed=len(rows),new_forwards=new_count,reused=reused,current={k:row[k] for k in ['seed','model','input_mode','cohort']}))
                    print('INPUT_CROSSOVER_RESULT',json.dumps({k:v for k,v in row.items() if k!='metrics'}|dict(f1=metrics['macro_f1'])),flush=True)
            assert parameter_digest(model)==before
            del model;torch.cuda.empty_cache()
    assert len(rows)==48 and new_count==21 and reused==27
    artifacts={}
    for cohort,d in datasets.items():
        keys=list(predictions[cohort]);path=out/(cohort+'_predictions.npz');np.savez_compressed(path,id=d['id'],y=d['y'],changed_by_1s=d['changed'],keys=np.asarray(keys),predictions=np.stack([predictions[cohort][k] for k in keys]))
        artifacts[path.name]=runner.legacy.digest(path)
    runner.atomic_json(out/'evaluated_inputs.json',dict(status='inference_complete',plan=plan,input_stats=input_stats,rows=rows,prediction_artifacts=artifacts,new_test_forwards=new_count,reused_conditions=reused,parameters_unchanged=True))
    pairs=[]
    for cohort,d in datasets.items():
        for seed in studies:
            for name in MODELS:
                full=predictions[cohort][f'{seed}/{name}/full'];limited=predictions[cohort][f'{seed}/{name}/1000ms'];changed=d['changed'];y=d['y']
                pairs.append(input_pair(rows,full,limited,y,changed,seed,name,cohort,names))
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,input_stats=input_stats,rows=rows,paired_input_effects=pairs,prediction_artifacts=artifacts,new_test_forwards=new_count,reused_conditions=reused,parameters_unchanged=True))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows),new_forwards=new_count,reused=reused))
    print('INPUT_CROSSOVER_COMPLETE',len(rows),new_count,reused,flush=True)


def self_check():
    runner.legacy.CLASSES=['a','b'];y=np.array([0,1,0]);full=np.array([0,1,1]);limited=np.array([1,1,0]);changed=np.array([True,False,True])
    rows=[dict(seed=42,model='teacher',input_mode=mode,cohort=cohort,metrics=runner.metrics(y,pred)) for cohort in ['other','target'] for mode,pred in [('full',full),('1000ms',limited)]]
    for r in rows[:2]:r['metrics']['macro_f1']=-100
    result=input_pair(rows,full,limited,y,changed,42,'teacher','target',runner.legacy.CLASSES)
    assert result['changed_predictions']==2 and result['correct_to_wrong']==result['wrong_to_correct']==1 and result['f1_delta_1s_minus_full_pp']==0
    try:input_pair(rows,full,1-limited,y,changed,42,'teacher','target',runner.legacy.CLASSES)
    except AssertionError:pass
    else:raise AssertionError('Unchanged-input mismatch accepted')
    print('PASS: four-part condition keys, paired label transitions and unchanged-input guard')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
