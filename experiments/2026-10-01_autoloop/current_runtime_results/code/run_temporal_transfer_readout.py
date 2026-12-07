"""Evaluate the six saved 4k-label temporal controls; no fitting or selection."""
import argparse,csv,json,statistics
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped
from run_quic22_teacher_input_crossover import COHORTS,input_pair

READ=lambda p:json.loads(Path(p).read_text())
SEEDS=[42,43,44]
ARMS=['recent','mixed']
MODES=['full','1000ms']


def aggregate(rows):
    lookup={(r['seed'],r['model'],r['input_mode'],r['cohort']):r['metrics'] for r in rows}
    expected={(s,a,m,c) for s in SEEDS for a in ARMS for m in MODES for c in COHORTS}
    assert len(rows)==len(lookup)==48 and set(lookup)==expected
    means=[];effects=[]
    for period,cohorts in [('2025_MarchMay',list(COHORTS)[:3]),('2022_Week47',['QUIC22_Week47'])]:
        for mode in MODES:
            values={}
            for arm in ARMS:
                values[arm]={str(seed):statistics.mean(lookup[seed,arm,mode,c]['macro_f1'] for c in cohorts) for seed in SEEDS}
                means.append(dict(period=period,model=arm,input_mode=mode,f1=statistics.mean(values[arm].values()),seed_f1=values[arm]))
            gains={str(seed):100*(values['mixed'][str(seed)]-values['recent'][str(seed)]) for seed in SEEDS}
            effects.append(dict(period=period,input_mode=mode,mixed_minus_recent_f1_pp=statistics.mean(gains.values()),seed_gain_pp=gains,all_positive=all(x>0 for x in gains.values())))
    return dict(means=means,temporal_mixture_effects=effects,weighting='Equal weight across seeds and recent months; paired seed gains; no independent-dataset confidence claim.')


def main(root):
    root=root.resolve();out=root/'temporal_transfer_readout';out.mkdir(exist_ok=False)
    rp=root/'temporal_transfer_readout_references.json';refs=READ(rp)
    for name,sha in refs['files'].items():assert runner.legacy.digest(root/name)==sha,name
    saved=READ(root/'temporal_sampling/current_runtime_recent/summary.json')
    names=READ(root/'evaluation/open_set_manifest.json')['classes']
    assert saved['status']=='stage_complete' and [r['seed'] for r in saved['rows']]==SEEDS
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    plan=dict(seeds=SEEDS,models=ARMS,inputs=MODES,classes=names,new_neural_fits=0,new_temperature_fits=0,new_test_forwards=48,validation_replays=6,
        reference_sha256=runner.legacy.digest(rp),cohort_sha256=COHORTS,source_sha256=runner.legacy.digest(__file__),
        protocol='Fixed six existing full-input teachers. Same200labels/class: recent=January200, mixed=January100 plus100 June-Dec2024. Same per-seed initialization and recipe; February full-input selection. Evaluate known100k/cohort at full stored prefix and inclusive raw1s. No fitting or checkpoint selection.',
        limitations=['4k labeled examples, no OE or deadline adaptation; not a matched replacement for the100k production teacher.','Same observed CESNET cohorts; QUIC22 is reverse-period transfer, not future deployment.','Mixture changes access to historical labels as well as temporal diversity. Models select different epochs.','Known-only classification; no rejection, independent-network or measured-latency claims. Full means at most30 stored packets.'])
    runner.atomic_json(out/'plan.json',plan)
    val=read_npz(root/'scaled_size_mixture/seed42/mix25/validation.npz');assert len(val['y'])==4000
    datasets={};predictions={c:{} for c in COHORTS}
    for cohort,sha in COHORTS.items():
        path=root/'cross_period_quic22/cohort_raw.npz' if cohort=='QUIC22_Week47' else root/f'evaluation/open_set_{cohort}.npz'
        assert runner.legacy.digest(path)==sha;raw=read_npz(path);known=raw['y']>=0
        assert len(raw['id'])==len(np.unique(raw['id']))==200000 and known.sum()==100000
        d={k:raw[k][known] for k in ['id','y','X']};d['X1']=cropped(d['X'],1000);d['changed']=np.any(d['X1']!=d['X'],axis=(1,2));datasets[cohort]=d
    rows=[];validation=[];lineage=[]
    for previous in saved['rows']:
        seed=previous['seed'];paired_records=[];paired_configs=[]
        for arm in ARMS:
            run=root/Path(previous[arm+'_run_dir']).relative_to('/content/quic_autoloop_20261001');work=run.parents[2]
            model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False);before=parameter_digest(model)
            assert runner.legacy.CLASSES==names and config['budget']==200 and config['seed']==seed
            assert record['checkpoint_sha256']==previous[arm+'_checkpoint_sha256']
            paired_records.append(record);paired_configs.append({k:v for k,v in config.items() if k!='name'})
            vp=g.scores(model,val['X'],config,'cuda').argmax(1).numpy();vm=runner.metrics(val['y'],vp)
            assert vm['confusion_matrix']==record['val']['confusion_matrix']
            assert abs(vm['macro_f1']-previous[arm+'_val_macro_f1'])<1e-12
            validation.append(dict(seed=seed,model=arm,macro_f1=vm['macro_f1'],confusion_exact=True))
            print('TEMPORAL_VALIDATION',seed,arm,vm['macro_f1'],flush=True)
            for cohort,d in datasets.items():
                for mode in MODES:
                    pred=g.scores(model,d['X'] if mode=='full' else d['X1'],config,'cuda').argmax(1).numpy()
                    key=f'{seed}/{arm}/{mode}';assert key not in predictions[cohort];predictions[cohort][key]=pred.astype(np.int16)
                    row=dict(seed=seed,model=arm,input_mode=mode,cohort=cohort,checkpoint_sha256=record['checkpoint_sha256'],selected_epoch=record['selected_epoch'],metrics=runner.metrics(d['y'],pred))
                    rows.append(row);runner.atomic_json(out/'progress.json',dict(status='evaluating',completed=len(rows),current={k:row[k] for k in ['seed','model','input_mode','cohort']}))
                    print('TEMPORAL_RESULT',json.dumps({k:row[k] for k in ['seed','model','input_mode','cohort']}|dict(f1=row['metrics']['macro_f1'])),flush=True)
            assert parameter_digest(model)==before;del model;torch.cuda.empty_cache()
        assert paired_configs[0]==paired_configs[1]
        assert paired_records[0]['initial_sha256']==paired_records[1]['initial_sha256']
        lineage.append(dict(seed=seed,initial_sha256=paired_records[0]['initial_sha256'],recipe_equal=True))
    artifacts={}
    for cohort,d in datasets.items():
        keys=list(predictions[cohort]);path=out/(cohort+'_predictions.npz')
        np.savez_compressed(path,id=d['id'],y=d['y'],changed_by_1s=d['changed'],keys=np.asarray(keys),predictions=np.stack([predictions[cohort][k] for k in keys]))
        artifacts[path.name]=runner.legacy.digest(path)
    result=dict(plan=plan,rows=rows,validation_replays=validation,lineage=lineage,prediction_artifacts=artifacts,new_test_forwards=len(rows),parameters_unchanged=True)
    runner.atomic_json(out/'evaluated_inputs.json',dict(status='inference_complete',**result))
    pairs=[input_pair(rows,predictions[c][f'{s}/{a}/full'],predictions[c][f'{s}/{a}/1000ms'],d['y'],d['changed'],s,a,c,names) for c,d in datasets.items() for s in SEEDS for a in ARMS]
    readout=aggregate(rows);runner.atomic_json(out/'summary.json',dict(status='stage_complete',**result,paired_input_effects=pairs,**readout))
    with (out/'means.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(readout['means'][0]));w.writeheader();w.writerows(readout['means'])
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('TEMPORAL_COMPLETE',json.dumps(readout),flush=True)


def self_check():
    rows=[dict(seed=s,model=a,input_mode=m,cohort=c,metrics=dict(macro_f1=.5+.1*(c=='QUIC22_Week47')+.02*(m=='full')+.01*(a=='mixed'))) for s in SEEDS for a in ARMS for m in MODES for c in COHORTS]
    result=aggregate(rows)
    assert len(result['means'])==8 and len(result['temporal_mixture_effects'])==4
    assert all(abs(r['mixed_minus_recent_f1_pp']-1)<1e-12 and r['all_positive'] for r in result['temporal_mixture_effects'])
    try:aggregate(rows[:-1]+[rows[0]])
    except AssertionError:pass
    else:raise AssertionError('Duplicated/missing condition accepted')
    from run_quic22_teacher_input_crossover import self_check as pair_check
    pair_check();print('PASS: complete unique condition grid and paired seed/month aggregation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
