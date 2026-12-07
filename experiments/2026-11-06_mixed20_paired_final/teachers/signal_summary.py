"""Label-conditional training and validation diagnostics for the three KD signals."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
SOURCE = EXPERIMENTS / '2026-11-01_student_improvements/inputs'
LEGACY = EXPERIMENTS / '2026-10-30_midterm_restart/main_recovered/training_0a6ed0ab2a84e29c/extracted/main_training/fits'


def align(path, ids, labels, key):
    with np.load(path) as saved:
        assert np.array_equal(ids,saved['id']) and np.array_equal(labels,saved['y'])
        p = saved[key].astype('float64')
        assert np.all(np.isfinite(p)) and np.allclose(p.sum(1),1,atol=.001)
        return p / p.sum(1,keepdims=True)


def setup(seed, split):
    tr = split=='jan_train'
    suffix = f's{seed}' if tr else 'validation'
    path = SOURCE / f'google_included20_{suffix}.npz'
    with np.load(path) as d:
        ids, y = d['id'], d['y']
        old = softmax(d['teacher_logits'].astype('float64'),axis=1) if tr else align(
            LEGACY/f'M2_s{seed}_n200/validation_predictions.npz',ids,y,'probabilities')
    strict_path = HERE/f'strict_s{seed}.npz' if tr else HERE/'strict/validation'/f's{seed}.npz'
    return y, {'M2':old, 'strict4k':align(strict_path,ids,y,'prob'),
               'expanded301':align(HERE/'targets'/f'{suffix}.npz',ids,y,'probs')}


def signal(seed, split):
    y, targets = setup(seed,split)
    pred_old = targets['M2'].argmax(1)
    for model,p in targets.items():
        pred = p.argmax(1)
        assigned = p[np.arange(len(y)), y]
        logs = np.log(np.maximum(p,1e-250))
        yield dict(seed=seed, split=split, teacher=model, n=len(y),
                   target_accuracy=float(np.mean(pred==y)),
                   mean_assigned_to_groundtruth=float(assigned.mean()),
                   mean_top_probability=float(p.max(1).mean()),
                   mean_entropy_nats=float(np.mean(-(p*logs).sum(1))),
                   groundtruth_nll=float(-np.log(np.maximum(assigned,1e-250)).mean()),
                   agrees_with_m2=float(np.mean(pred==pred_old)),
                   m2_wrong_variant_right=int(np.sum((pred_old!=y)&(pred==y))),
                   m2_right_variant_wrong=int(np.sum((pred_old==y)&(pred!=y))))


if __name__ == '__main__':
    rows = [r for seed in range(201,206) for split in ['jan_train','feb_validation'] for r in signal(seed,split)]
    path = HERE / 'signal_summary.csv'
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for kind in ['jan_train','feb_validation']:
        for t in ['M2','strict4k','expanded301']:
            subset = [r for r in rows if r['split']==kind and r['teacher']==t]
            print(kind,t,*[f'{np.mean([r[k] for r in subset]):.6f}' for k in
                ('target_accuracy','mean_assigned_to_groundtruth','mean_entropy_nats','groundtruth_nll','agrees_with_m2')])
