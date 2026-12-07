"""Prespecified paired temporal-prediction bootstrap; never fit or select models."""
import json
from pathlib import Path
import numpy as np
from campaign import HERE,digest
from train import write_json,utc

COMPARISONS=[
    ('full30_n50_extra_inputs','semi','seed{seed}_n50',[42,43,44],'embedded_supervised_KD','embedded_pseudo_KD'),
    ('prefix5_n50_new_seeds_extra_inputs','robustness','packet5_seed{seed}_n50',list(range(45,55)),'robust_embedded_supervised_KD','robust_embedded_pseudo_KD'),
    ('full30_n50_residual_output_KD','followups','seed{seed}_n50',[42,43,44],'residual_CE','residual_KD')]


def f1(y,pred):
    matrix=np.bincount(y*6+pred,minlength=36).reshape(6,6)
    denom=matrix.sum(0)+matrix.sum(1)
    return float(np.divide(2*matrix.diagonal(),denom,out=np.zeros(6,dtype=float),where=denom!=0).mean())


def paired_bootstrap(y,baseline,candidate,repetitions=2000,seed=20261005):
    if baseline.shape!=candidate.shape or baseline.shape[1]!=len(y):raise ValueError('Prediction rows or model counts differ')
    classes=[np.flatnonzero(y==c) for c in range(6)]
    if any(len(c)==0 for c in classes):raise ValueError('Missing class in conditional bootstrap')
    def gain(indices):
        return 100*np.mean([f1(y[indices],b[indices])-f1(y[indices],a[indices]) for a,b in zip(baseline,candidate)])
    point=gain(np.arange(len(y)));rng=np.random.default_rng(seed)
    values=np.asarray([gain(np.concatenate([rng.choice(c,len(c),replace=True) for c in classes])) for _ in range(repetitions)])
    return dict(mean_difference_pp=point,conditional_95pct_interval_pp=np.percentile(values,[2.5,97.5]).tolist(),repetitions=repetitions)


def main():
    evaluation=json.loads((HERE/'temporal_evaluation.json').read_text())
    if evaluation['status']!='complete':raise RuntimeError('All frozen temporal predictions must finish first')
    frozen=HERE/'frozen_selection.json';selection=json.loads(frozen.read_text());freeze_sha=digest(frozen);rows=[]
    for name,section,pattern,seeds,baseline_arm,candidate_arm in COMPARISONS:
        baseline=[];candidate=[];reference=None;artifacts={}
        for seed in seeds:
            arms=selection[section][pattern.format(seed=seed)]
            for arm,target in [(baseline_arm,baseline),(candidate_arm,candidate)]:
                p=Path(arms[arm]);record=json.loads((p/'test_march.json').read_text())
                if record['frozen_selection_sha256']!=freeze_sha:raise ValueError('Temporal prediction freeze differs')
                path=p/'test_march_predictions.npz'
                with np.load(path,allow_pickle=False) as a:
                    identity=(a['id'].copy(),a['y'].copy(),a['date'].copy())
                    if reference is None:reference=identity
                    if any(not np.array_equal(x,z) for x,z in zip(reference,identity)):raise ValueError('Paired temporal identity differs')
                    pred=a['logits'].argmax(1);target.append(pred)
                    if abs(f1(a['y'],pred)-record['metrics']['macro_f1'])>1e-12:raise ValueError('Stored predictions disagree with evaluated metric')
                artifacts[str(path)]=digest(path)
        estimate=paired_bootstrap(reference[1],np.asarray(baseline),np.asarray(candidate))
        rows.append(dict(name=name,section=section,seeds=seeds,baseline=baseline_arm,candidate=candidate_arm,
            flows=len(reference[1]),prediction_artifact_sha256=artifacts,**estimate))
    write_json(HERE/'paired_uncertainty.json',dict(status='complete',frozen_selection_sha256=freeze_sha,source_sha256=digest(__file__),rows=rows,updated_utc=utc(),
        limitations=['Within-class resampling of the same temporal flow IDs, paired across every fixed model and seed',
            'Intervals condition on trained models and this sampled month; they do not include retraining, independent-period, or operating-class-mix uncertainty',
            'Three comparison families chosen before March from development evidence; intervals are descriptive and not multiplicity-adjusted hypothesis tests',
            'No fitting, model selection, threshold tuning, or new inference in this analysis']))


if __name__=='__main__':main()
