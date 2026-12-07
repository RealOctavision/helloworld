"""Transfer the fixed 250/500ms policy to the existing QUIC22 cohort; no fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_deadline_latency_budget import cropped, waiting
from run_deadline_staged_exit import staged, EARLY
from run_quic22_week47 import evaluate_quic22
from run_deadline_teacher_ensemble import ANCHORS, NAME

READ=lambda p:json.loads(Path(p).read_text())
REFERENCES={
    'deadline_latency_budget/summary.json':'61ef98382f89ec5c1b47cc87dc4d3b11c706b5d772739d108fa47914a0282cc1',
    'cross_period_quic22/cohort_manifest.json':'d3995641d0ec34930ca8d5ccfd32e1facb89e928135376c800c2e2124d2d50b2',
    'cross_period_quic22/teacher_1000ms/metrics.json':'708702f7bbd21160369813953b7fa715e57294152a184b121b72270d1314515b',
    'cross_period_quic22/cohort_raw.npz':'f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'}


def main(root,seed=42):
    assert seed in ANCHORS
    root=root.resolve();out=root/'deadline_staged_quic22' if seed==42 else root/f'deadline_staged_quic22_seed_confirmation/seed{seed}'
    study_path='deadline_latency_budget/summary.json' if seed==42 else f'deadline_latency_seed_confirmation/seed{seed}/summary.json'
    refs=dict(REFERENCES)
    if seed!=42:
        del refs['deadline_latency_budget/summary.json'];del refs['cross_period_quic22/teacher_1000ms/metrics.json']
        refs[study_path]={43:'a0c6b1fc79e902c2258889d3e8952fa026e010f34f221a0b946a250dd921c2c1',44:'bc00d502f86a659eaa559ecd494d49a11a2ced377d63cc295e87ea148abf5925'}[seed]
    for name,sha in refs.items():assert runner.legacy.digest(root/name)==sha,name
    study=READ(root/study_path);manifest=READ(root/'cross_period_quic22/cohort_manifest.json')
    assert study['status']==manifest['status']=='stage_complete'
    assert study['plan']['checkpoint_sha256']==ANCHORS[seed]
    raw=read_npz(root/'cross_period_quic22/cohort_raw.npz');known=raw['y']>=0
    assert len(raw['id'])==len(np.unique(raw['id']))==200000 and known.sum()==100000
    assert np.char.startswith(raw['id'],'CESNET-QUIC22:').all()
    assert ((raw['date']>='20221121')&(raw['date']<='20221127')).all()
    predictions={}
    if seed==42:
        reference=READ(root/'cross_period_quic22/teacher_1000ms/metrics.json')
        assert reference['checkpoint_sha256']==ANCHORS[seed]
        previous=root/'cross_period_quic22/teacher_1000ms/scores.npz'
        assert runner.legacy.digest(previous)==reference['scores_sha256']
        anchor=read_npz(previous)
        assert all(np.array_equal(anchor[k],raw[k]) for k in ['id','y','app'])
        predictions[1000]=dict(pred=anchor['pred'],confidence=anchor['msp'])
    out.parent.mkdir(exist_ok=True)
    out.mkdir(exist_ok=False)
    plan=dict(seed=seed,new_fits=0,new_model_forwards=2 if seed==42 else 3,checkpoint_sha256=ANCHORS[seed],references_sha256=refs,
        protocol='Frozen250/500/1000ms February temperatures and thresholds; inclusive rawIPT cropping. Fixed250ms MSP>=.99 partialprefix earlyaccept, otherwise500ms fallback. No threshold search or fitting. Existing1s predictions reused for seed42; newly computed for43/44.',
        background_codes=[0,109,110],limitations=['Same CESNET reverseperiod alreadyobserved cohort; not independentnetwork validation.',
            'Waiting excludes capture, queue and inference. Earlyexit may require two forwards. Outside classes can be pretraining-exposed.',
            'Mixedstage MSPs are policy scores. Matchedretention thresholds are test-label diagnostics, not deployment calibration.'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,g.__file__,runner.__file__,
            __import__('run_deadline_latency_budget').__file__,__import__('run_deadline_staged_exit').__file__,__import__('run_quic22_week47').__file__]})
    runner.atomic_json(out/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    work=root/f'scaled_size_mixture/seed{seed}/mix25';run=work/f'runs/seed{seed}_n5000'/NAME
    model,config,record=g.load_run(work,run,'cuda');model.requires_grad_(False);before=parameter_digest(model)
    assert record['checkpoint_sha256']==ANCHORS[seed] and config['seed']==seed and runner.legacy.CLASSES==manifest['policy']['classes']
    rows=[]
    for deadline in [250,500,1000]:
        calibration=study['calibrations'][str(deadline)]
        if deadline not in predictions:
            logits=g.scores(model,cropped(raw['X'],deadline),config,'cuda')
            predictions[deadline]=dict(pred=logits.argmax(1).numpy(),confidence=g.confidence(logits,calibration['temperature']))
        values=predictions[deadline];groups=evaluate_quic22(raw,values['pred'],values['confidence'],calibration['rejection_threshold'],manifest['policy']['app_codes'])
        if seed==42 and deadline==1000:assert groups==reference['groups']['msp']
        wait=waiting(raw['X'],deadline);path=out/f'{deadline}_predictions.npz'
        np.savez_compressed(path,id=raw['id'],y=raw['y'],**values,decision_wait_ms=wait)
        row=dict(label=str(deadline),groups=groups,calibration=calibration,mean_wait_known_ms=float(wait[known].mean()),predictions_sha256=runner.legacy.digest(path))
        rows.append(row);print('QUIC22_DEADLINE_RESULT',deadline,groups['all']['metrics']['natural']['macro_f1'],row['mean_wait_known_ms'],flush=True)
    eligible=(cropped(raw['X'],250)[:,1]!=0).sum(1)<30;threshold=study['calibrations']['500']['rejection_threshold']
    pred,score,stop=staged(predictions[250],predictions[500],eligible,threshold)
    final_wait=waiting(raw['X'],500);wait=np.where(stop,250,final_wait)
    assert np.all(final_wait[eligible]>250) and np.all(wait<=final_wait)
    assert np.array_equal(stop,wait<final_wait)
    groups=evaluate_quic22(raw,pred,score,threshold,manifest['policy']['app_codes'])
    final=predictions[500];changed=pred!=final['pred'];named=(~known)&~np.isin(raw['app'],[0,109,110])
    added=(score>=threshold)&(final['confidence']<threshold);path=out/'staged_predictions.npz'
    np.savez_compressed(path,id=raw['id'],y=raw['y'],pred=pred,confidence=score,early=stop,decision_wait_ms=wait)
    row=dict(label='staged',groups=groups,threshold=threshold,early_threshold=EARLY,
        mean_wait_known_ms=float(wait[known].mean()),early_known_rate=float(stop[known].mean()),early_named_rate=float(stop[named].mean()),
        known_changed_predictions=int((known&changed).sum()),known_correct_to_wrong=int((known&changed&(final['pred']==raw['y'])).sum()),
        known_wrong_to_correct=int((known&changed&(pred==raw['y'])).sum()),added_named_false_accept=int((added&named).sum()),predictions_sha256=runner.legacy.digest(path))
    rows.append(row);assert parameter_digest(model)==before
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    print('QUIC22_STAGED_COMPLETE',json.dumps({k:v for k,v in row.items() if k!='groups'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=[42,43,44],default=42);a=p.parse_args();main(a.root,a.seed)
