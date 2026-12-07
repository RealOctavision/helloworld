"""Resolve >2x sequential-seed timing drift using fully crossed random-order calls."""
import csv
import importlib.util
import os
import platform
import sys
import time

import numpy as np
import torch

from shared import HERE,DATA,SEEDS,replay,save_csv,save_json,setup
from selection import timestamp
from benchmark import load_package,raw_prob as prob
from dual import load_encoder
from tiny_recovery import Recovered
DEST=HERE/'deployment'

@torch.inference_mode()
def run():
    base=DEST/'receipt.json'
    assert replay.read(base)['cost_sha256']==replay.sha(DEST/'cost.csv')
    models={}
    states={}
    integration=HERE.parent
    teacher_dir=integration/'teacher/extended/deployment'
    trec=replay.read(teacher_dir/'receipt.json')['rows']
    spec=importlib.util.spec_from_file_location("crossed_extended_teacher",integration/'teacher/package_teacher.py')
    tp=importlib.util.module_from_spec(spec);spec.loader.exec_module(tp)
    kd=integration/'kd'
    sys.path.insert(0,str(kd))
    from frozen_kd import load_student as load_B
    sys.path.insert(0,str(kd/'representations'))
    from repr_model import load_representation
    kd_lock=replay.read(kd/'crossed/lock.json')
    repr_lock=replay.read(kd/'representations/lock.json')
    for s in SEEDS:
        for a in ('cnn33','representative','tiny_representative'):
            path=DEST/f'{a}_s{s}.pt'
            models[(s,a)]=load_package(path)
            states[(s,a)]=path
        for label,family in [('teacher','baseline'),('new_teacher','champion')]:
            path=teacher_dir/f'{family}_{s}.zip'
            info=next(r for r in trec if r['seed']==s and r['family']==family)
            assert replay.sha(path)==info['archive_sha']
            models[(s,label)]=tp.PackedTeacher(path)
            states[(s,label)]=path
        models[(s,'B443')]=load_B(s,s,'KD')
        states[(s,'B443')]=kd/kd_lock['checkpoints'][f'{s}_{s}']['KD']['checkpoint']
        models[(s,'M461')]=load_representation(s,'selected')
        states[(s,'M461')]=kd/repr_lock['deployed'][str(s)]['path']
        if (HERE/'dual/receipt.json').exists():
            row=replay.read(HERE/'dual/lock.json')['arms']['selected']['seeds'][str(s)]
            path=HERE/'dual'/row['path']
            assert replay.sha(path)==row['sha256']
            models[(s,'dual_selected')]=load_encoder(torch.load(path,weights_only=True,map_location='cpu'))
            states[(s,'dual_selected')]=path
        if (HERE/'tiny_recovery/receipt.json').exists():
            row=replay.read(HERE/'tiny_recovery/lock.json')['arms']['selected']['seeds'][str(s)]
            path=HERE/'tiny_recovery'/row['path']
            assert replay.sha(path)==row['sha256']
            pp=torch.load(path,weights_only=True,map_location='cpu')
            model=Recovered(pp['active']);model.load_state_dict(pp['state'])
            models[(s,'tiny_recovered')]=model.eval()
            states[(s,'tiny_recovered')]=path
    with np.load(DATA/'val_202503.npz') as d:
        rng=np.random.default_rng(20261107)
        x=d['X'][rng.choice(len(d['id']),256,replace=False)].astype('f4')
    rng=np.random.default_rng(20261109)
    keys=list(models)
    singles={k:[] for k in keys}; bat={k:[] for k in keys}
    for j in range(32+512):
        xx=x[j%256:j%256+1]
        for idx in rng.permutation(len(keys)):
            k=keys[idx]
            tic=time.perf_counter_ns()
            prob(models[k],xx)
            elapsed=(time.perf_counter_ns()-tic)/1e6
            if j>=32:singles[k].append(elapsed)
    for j in range(18):
        xx=x[:128] if j%2==0 else x[128:]
        for idx in rng.permutation(len(keys)):
            k=keys[idx]
            tic=time.perf_counter_ns()
            prob(models[k],xx)
            elapsed=(time.perf_counter_ns()-tic)/1e6/128
            if j>=2:bat[k].append(elapsed)
    rows=[]
    for (s,a),v in singles.items():
        k=(s,a)
        p50,p95=np.quantile(v,[.5,.95])
        blocks=np.median(np.reshape(v,(4,-1)),axis=1)
        rows.append(dict(seed=s,arm=a,state_bytes=states[k].stat().st_size,state_sha256=replay.sha(states[k]),
                    n_single=len(v),p50_ms=p50,p95_ms=p95,block_min_p50=blocks.min(),block_max_p50=blocks.max(),
                    batch128_ms_per_flow=np.median(bat[k]),p50_speedup=np.median(singles[(s,'teacher')])/p50,
                    p50_speedup_vs_new_teacher=np.median(singles[(s,'new_teacher')])/p50))
    save_csv(DEST/'cpu_crossed.csv',rows)
    save_json(DEST/'cpu_crossed_raw.json',dict(single={f'{s}_{a}':v for (s,a),v in singles.items()},
              batch128={f'{s}_{a}':v for (s,a),v in bat.items()}))
    with (HERE/'early_gate/scores.csv').open() as f: early=list(csv.DictReader(f))
    sub=[]
    for r in early:
        row=next(q for q in rows if int(r['seed'])==q['seed'] and q['arm']=='representative')
        model_ms=row['p50_ms']*float(r['mean_calls'])
        sub.append(dict(month=r['month'],seed=r['seed'],policy=r['policy'],mean_calls=r['mean_calls'],
                        simulated_wait_ms=r['mean_wait_ms'],revised_model_p50_ms_per_call=row['p50_ms'],
                        estimated_compute_ms_per_flow=model_ms,estimated_wait_plus_compute_ms=float(r['mean_wait_ms'])+model_ms))
    save_csv(HERE/'early_gate/cost_recheck.csv',sub)
    save_json(DEST/'crossed_receipt.json',dict(utc=timestamp(),prior_cost_sha256=replay.sha(DEST/'cost.csv'),teacher_packed_receipt=replay.sha(teacher_dir/'receipt.json'),
         teacher_source_sha256=replay.sha(integration/'teacher/package_teacher.py'),B_lock=replay.sha(kd/'crossed/lock.json'),M_lock=replay.sha(kd/'representations/lock.json'),
         reason='Sequential seed blocks showed >2x median difference for equal fixed architecture. Preserve them and shuffle all models AND both seeds every round. Four blocks of 128 single probes plus 16 batches.',cpu_count=os.cpu_count(),
         platform=platform.platform(),pytorch=torch.__version__,numpy=np.__version__,
         code_sha256=replay.sha(HERE/'cost_recheck.py'),records_sha256=replay.sha(DEST/'cpu_crossed.csv'),
         raw_sha256=replay.sha(DEST/'cpu_crossed_raw.json'),early_sensitivity_sha256=replay.sha(HERE/'early_gate/cost_recheck.csv')))


if __name__=='__main__':
    setup();run()
