"""Measure standalone vs selected actual resident 53-student + nonGoogle13 + 1:1 blend."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
sys.path.insert(0,str(ROOT/'side_experiments/2026-11-06_specificity53/students'))
import student_predictor
HIST = ROOT/'side_experiments/2026-11-05_temporal_robustness'
sys.path.insert(0,str(HIST))
import replay_core as rc

SEEDS = (501,502)


def inputs():
    rng = np.random.default_rng(2026110713)
    xs, ids, months = [],[],[]
    targets = {seed:[[],[]] for seed in SEEDS}
    for month in (202409,202411):
        with np.load(D/'errors/hangouts53/data'/f'val{month}.npz') as z:
            w = z['weight'].astype('f8')
            ix = rng.choice(len(w),256,replace=True,p=w/w.sum())
            xs.append(z['X'][ix].astype('f4')); ids.append(z['id'][ix])
            months.append(np.full(len(ix),month))
            for seed in SEEDS:
                with np.load(HERE.parent/'predictions'/f'val{month}_{seed}.npz') as p:
                    np.testing.assert_array_equal(p['id'],z['id'])
                    for j,field in enumerate(('student_base','student__nongoogle__blend__guard')):
                        targets[seed][j].append(p[field][ix])
    return np.concatenate(xs),np.concatenate(ids),np.concatenate(months),{s:[np.concatenate(v) for v in vs] for s,vs in targets.items()}


def live(arm, x, student, expert, indices, active):
    prob = student({'X':x})[0]
    base = int(prob.argmax())
    if arm == 0 or not active[base]:
        return base,False
    p = prob[indices].astype('f8')
    second = expert.prob(x)[0]
    return int(indices[(p/p.sum() + second).argmax()]),True


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    xs,ids,months,expected = inputs()
    independent_receipt = rc.read(D/'secondary_route53/latency/receipt.json')
    assert hashlib.sha256(ids.tobytes()).hexdigest() == independent_receipt['input_sha']
    codes = np.array(rc.read(HIST/'protocol.json')['cohorts']['nongoogle13']['codes'])
    flags = np.isin(np.arange(53),codes)
    assert not flags[15] and len(codes)==13
    # In exact deployment these weights reside continuously and are loaded once.
    pairs = {seed:(student_predictor.make_predictor(seed,{'model':'student447'}),
                   rc.Student('nongoogle13',seed-200,'prefix3')) for seed in SEEDS}
    rng = np.random.default_rng(20261107915)
    order = np.r_[rng.choice(len(xs),32,replace=False),rng.permutation(len(xs))]
    rows = []
    arms = [(s,a) for s in SEEDS for a in (0,1)]
    with torch.inference_mode(),threadpool_limits(limits=1):
        for itr,ix in enumerate(order):
            x = xs[ix:ix+1]
            for pos in rng.permutation(len(arms)):
                seed,arm = arms[pos]
                student,expert = pairs[seed]
                t0 = time.perf_counter_ns()
                answer,called = live(arm,x,student,expert,codes,flags)
                elapsed = (time.perf_counter_ns()-t0)/1e6
                want_call = arm==1 and flags[expected[seed][0][ix]]
                assert called==want_call and answer==expected[seed][arm][ix], (seed,arm,ix,answer,expected[seed][arm][ix])
                if itr>=32:
                    rows.append(dict(seed=seed,arm='baseline' if arm==0 else 'nongoogle_blend',draw=int(ix),
                                     month=int(months[ix]),called=int(called),latency_ms=elapsed))
    out = []
    for seed,arm in arms:
        name = 'baseline' if arm==0 else 'nongoogle_blend'
        armrows = [r for r in rows if r['seed']==seed and r['arm']==name]
        for selected in ['all','called','uncalled'] if arm else ['all']:
            take = [r for r in armrows if selected=='all' or bool(r['called'])==(selected=='called')]
            tt = np.array([r['latency_ms'] for r in take])
            out.append(dict(seed=seed,arm=name,subset=selected,n=len(take),
                            called=sum(r['called'] for r in take),mean_ms=float(tt.mean()),
                            p50_ms=float(np.quantile(tt,.5)),p95_ms=float(np.quantile(tt,.95))))
    for fname, records in [('student_end_to_end.csv',out),('timing_traces.csv',rows)]:
        with (HERE/fname).open('w',newline='') as fp:
            writer = csv.DictWriter(fp,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    receipt = dict(n=len(xs),unique_ids=len(np.unique(ids)),same_panel_as_original53=True,input_ids_sha=hashlib.sha256(ids.tobytes()).hexdigest(),
                   input_sha=hashlib.sha256(xs.tobytes()).hexdigest(),script=rc.sha(Path(__file__)),
                   package=dict(torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform()),
                   metrics_sha=rc.sha(HERE/'student_end_to_end.csv'),trace_sha=rc.sha(HERE/'timing_traces.csv'),
                   mismatch=0,warmup=32,batch=1,randomized_paired_arms=True,threads=torch.get_num_threads(),
                   interop_threads=torch.get_num_interop_threads(),labels_read=False,
                   note='512 draws, equal development months, weighted with replacement per month. All 53 and specialist outputs are generated online. Integer predictions and routing bits agree with the saved all-53 run for every draw and warmup. No flow I/O, packet-collection, model init or network transport in per-flow times.')
    rc.dump(HERE/'student_end_to_end.json',receipt)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
