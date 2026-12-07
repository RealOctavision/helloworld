"""Replay one fixed250ms high-confidence /500ms fallback policy, without model forwards."""
import argparse
import json
from pathlib import Path
import numpy as np
import runner
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped,waiting
from run_deadline_teacher_ensemble import evaluate_scores,ANCHORS,VALIDATION_SHA
from run_teacher_outlier_exposure import MONTH_HASHES
from run_monthly_open_set import input_keys

READ=lambda p:json.loads(Path(p).read_text())
EARLY=.99


def staged(early,final,eligible,threshold):
    assert 0<threshold<EARLY<1 and len(early['pred'])==len(final['pred'])==len(eligible)
    stop=eligible&(early['confidence']>=EARLY)
    pred=np.where(stop,early['pred'],final['pred'])
    score=np.where(stop,early['confidence'],final['confidence'])
    assert np.all((final['confidence']<threshold)|(score>=threshold))
    return pred,score,stop


def main():
    base=Path(__file__).resolve().parent;root=base/'current_runtime_results';out=root/'deadline_staged_exit';out.mkdir(exist_ok=False)
    folders={42:root/'deadline_latency_budget',**{seed:root/f'deadline_latency_seed_confirmation/seed{seed}' for seed in [43,44]}}
    studies={seed:READ(p/'summary.json') for seed,p in folders.items()}
    for seed,s in studies.items():assert s['status']=='stage_complete' and s['plan']['checkpoint_sha256']==ANCHORS[seed]
    names=READ(base/'evaluation/open_set_manifest.json');runner.legacy.CLASSES=names['classes']
    path=root/'expanded/validation.npz';assert runner.legacy.digest(path)==VALIDATION_SHA;val=read_npz(path)
    negatives_path=base/'rejector_data/january_rejector_train.npz'
    assert runner.legacy.digest(negatives_path)=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    negatives=read_npz(negatives_path);negative_keys=input_keys(cropped(negatives['X'][negatives['y']<0],1000))
    plan=dict(seeds=list(folders),early_deadline_ms=250,final_deadline_ms=500,early_threshold=EARLY,new_fits=0,new_model_forwards=0,
        protocol='At250ms, accept partialprefix if calibrated250msMSP>=0.99 and fewerthan30packets observed. Otherwise use existing500msprediction/MSP/threshold, finishingat30thpacket-or500mstimeout. Complete30packetprefixes before250ms use baseline500ms policy at the alreadyobserved30thpacket. No newthreshold calibration or sweep.',
        limitations=['Adaptive replay on sameobservedcohorts; notindependenttest or actualonlinecapture.', 'Combined MSPs are policy scores, not independentlyvalidated conditional probabilities. Matched-retention curves arediagnostic; fixedoperatingpolicy uses unchangedFebruary500ms threshold.',
            'Earlyaccept can add outsidefalseaccepts but cannot remove them under unchangedfinalthreshold.'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,__import__('run_deadline_latency_budget').__file__,__import__('run_deadline_teacher_ensemble').__file__,__import__('run_monthly_open_set').__file__]},
        summary_sha256={str(seed):runner.legacy.digest(p/'summary.json') for seed,p in folders.items()},evaluation_sha256=MONTH_HASHES)
    runner.atomic_json(out/'plan.json',plan);calibrations={}
    eligible_val=(cropped(val['X'],250)[:,1]!=0).sum(1)<30
    for seed,folder in folders.items():
        files=[folder/f'validation_{d}.npz' for d in [250,500]]
        for p in files:assert runner.legacy.digest(p)==studies[seed]['validation_artifacts'][p.name]
        a,b=map(read_npz,files)
        assert all(np.array_equal(x[k],val[k]) for x in [a,b] for k in ['id','y'])
        threshold=studies[seed]['calibrations']['500']['rejection_threshold'];pred,score,stop=staged(a,b,eligible_val,threshold)
        calibration=dict(threshold=threshold,source='Unchanged500ms February threshold; no newfit.',known_retention=float((score>=threshold).mean()),baseline_known_retention=float((b['confidence']>=threshold).mean()),early_fraction=float(stop.mean()),
            validation_f1=runner.metrics(val['y'],pred)['macro_f1'],baseline_validation_f1=runner.metrics(val['y'],b['pred'])['macro_f1'])
        calibrations[str(seed)]=calibration
        np.savez_compressed(out/f'validation_seed{seed}.npz',id=val['id'],y=val['y'],pred=pred,confidence=score,early=stop)
    runner.atomic_json(out/'calibrations.json',calibrations);rows=[]
    for month,sha in MONTH_HASHES.items():
        source=base/f'evaluation/open_set_{month}.npz';assert runner.legacy.digest(source)==sha;data=read_npz(source)
        known=data['y']>=0;named=(~known)&~np.isin(data['app'],[0,51,52])
        early_input=cropped(data['X'],250);eligible=(early_input[:,1]!=0).sum(1)<30
        seen_early=np.isin(input_keys(early_input),negative_keys);del early_input
        seen_final=np.isin(input_keys(cropped(data['X'],500)),negative_keys)
        final_wait=waiting(data['X'],500)
        assert np.all(final_wait[eligible]>250)
        for seed,folder in folders.items():
            runner.atomic_json(out/'progress.json',dict(status='running',seed=seed,month=month,completed=len(rows)))
            ref={d:next(r for r in studies[seed]['rows'] if r['month']==month and r['deadline_ms']==d) for d in [250,500]}
            paths=[root/ref[d]['predictions_path'] for d in [250,500]]
            for d,p in zip([250,500],paths):assert runner.legacy.digest(p)==ref[d]['predictions_sha256']
            a,b=map(read_npz,paths);assert all(np.array_equal(x[k],data[k]) for x in [a,b] for k in ['id','y'])
            threshold=calibrations[str(seed)]['threshold'];pred,score,stop=staged(a,b,eligible,threshold)
            wait=np.where(stop,250,final_wait)
            masks=dict(all=np.ones(len(known),bool),without_exact_negative_training_inputs=~np.where(stop,seen_early,seen_final))
            groups=evaluate_scores(data,pred,score,threshold,names['app_names'],masks)
            changed=pred!=b['pred'];harm=known&changed&(b['pred']==data['y']);benefit=known&changed&(pred==data['y'])
            added=(score>=threshold)&(b['confidence']<threshold)
            assert np.all(wait<=final_wait) and np.all(stop==((wait<final_wait)))
            assert np.array_equal(np.flatnonzero((b['confidence']>=threshold)&(score<threshold)),np.array([],dtype=np.int64))
            destination=out/f'seed{seed}_{month}_predictions.npz'
            np.savez_compressed(destination,id=data['id'],y=data['y'],pred=pred,confidence=score,early=stop,decision_wait_ms=wait)
            row=dict(seed=seed,month=month,groups=groups,baseline=ref[500]['groups'],
                early_known_rate=float(stop[known].mean()),early_named_rate=float(stop[named].mean()),
                known_changed_predictions=int((known&changed).sum()),known_correct_to_wrong=int(harm.sum()),known_wrong_to_correct=int(benefit.sum()),
                added_named_false_accept=int((added&named).sum()),mean_wait_known_ms=float(wait[known].mean()),baseline_wait_known_ms=float(final_wait[known].mean()),
                predictions_sha256=runner.legacy.digest(destination))
            rows.append(row);runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,calibrations=calibrations,rows=rows))
            g=groups['all'];old=ref[500]['groups']['all']
            print('STAGED_EXIT_RESULT',json.dumps(dict(seed=seed,month=month,f1=g['metrics']['natural']['macro_f1'],f1_delta_pp=100*(g['metrics']['natural']['macro_f1']-old['metrics']['natural']['macro_f1']),
                fixed_named_far_delta_pp=100*(g['breakdown']['named_unknown_apps']['accept_rate']-old['breakdown']['named_unknown_apps']['accept_rate']),early_known=row['early_known_rate'],wait_ms=row['mean_wait_known_ms'])),flush=True)
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,calibrations=calibrations,rows=rows,new_fits=0,new_model_forwards=0))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('DEADLINE_STAGED_EXIT_COMPLETE',len(rows),flush=True)


def self_check():
    early=dict(pred=np.array([1,1,1,1]),confidence=np.array([.99,.999,.989,.999]))
    final=dict(pred=np.array([0,0,0,0]),confidence=np.array([.2,.2,.9,.2]))
    pred,score,stop=staged(early,final,np.array([True,False,True,True]),.5)
    assert pred.tolist()==[1,0,0,1] and stop.tolist()==[True,False,False,True]
    assert (score>=.5).tolist()==[True,False,True,True]
    print('PASS:inclusive0.99 threshold, complete-prefix fallback, late acceptance preserved')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    else:main()
