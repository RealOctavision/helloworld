"""Measure actual weight changes and matched resident CPU latency on historical validation flows."""
import csv
import os
import time
from statistics import median
from model import *


def save(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)


def audit():
    p.core.setup(1)
    changes=[]
    for seed in (501,502):
        for arm,origin in [('full_kd','original'),('rank_kd','direct'),('rank_ce','direct')]:
            before=load_variant(seed,origin);after=load_variant(seed,arm)
            pairs=list(zip(before.named_parameters(),after.named_parameters()))
            assert len(pairs)==len(list(after.parameters()))
            for (name,ref),(name2,cur) in pairs:
                assert name==name2
                a,b=ref.detach().double(),cur.detach().double()
                delta=b-a
                changes.append(dict(seed=seed,model=arm,tensor=name,coordinates=a.numel(),changed_coordinates=int((a!=b).sum()),
                                    before_l2=float(a.norm()),delta_l2=float(delta.norm()),
                                    max_absolute_delta=float(delta.abs().max())))
            assert tensors_sha(dict(before.named_buffers()))==tensors_sha(dict(after.named_buffers()))
    save(HERE/'weight_changes.csv',changes)

    # Use the previously saved 53-way validation inputs only, with a disjoint warmup.
    rng=np.random.default_rng(2026110753)
    parts=[]
    for month in (202409,202411):
        d=p.core.load_data(f'val_{month}')
        sel=rng.choice(len(d['y']),size=144,replace=False,p=d['weight']/d['weight'].sum())
        parts.append(d['X'][sel])
    x=np.concatenate(parts)
    x=x[rng.permutation(len(x))]
    cases={}
    for seed in (501,502):
        teacher=p.fusion.make_predictor(seed)
        cases[(seed,'teacher')]=lambda data,teacher=teacher:teacher({'X':data}).argmax(1)
        for arm in ('original','full_kd','rank_kd'):
            net=load_variant(seed,arm)
            cases[seed,arm]=lambda data,net=net:predict(net,data)
    reference={k:f(x) for k,f in cases.items()}
    timings={k:[] for k in cases}
    order=list(cases)
    lo=os.getloadavg()[0]
    for i in range(len(x)):
        one=x[i:i+1]
        for j in rng.permutation(len(order)):
            k=order[j]; fn=cases[k]
            start=time.perf_counter_ns(); pred=int(fn(one)[0]);elapsed=(time.perf_counter_ns()-start)*1e-6
            assert pred==reference[k][i],(i,k,pred,reference[k][i])
            if i>=32:timings[k].append(elapsed)
    rows=[]
    for (seed,arm),series in timings.items():
        teacher=timings[seed,'teacher']
        rows.append(dict(seed=seed,arm=arm,calls=len(series),p50_ms=median(series),
            p95_ms=float(np.quantile(series,.95)),teacher_p50_speed_ratio=median(teacher)/median(series),
            teacher_p95_speed_ratio=float(np.quantile(teacher,.95)/np.quantile(series,.95))))
    save(HERE/'latency.csv',rows)
    (HERE/'audit_receipt.json').write_text(json.dumps(dict(weights=p.core.sha(HERE/'weight_changes.csv'),
              latency=p.core.sha(HERE/'latency.csv'),seed_files={s:p.core.sha(HERE/f'seed_{s}.json') for s in (501,502)},
              implementation=p.core.sha(__file__),warmup=32,calls_per_case=256,cpu_threads=torch.get_num_threads(),
              input_sha=p.digest_array(x),parity_mismatches=0,load1_min_before_after=[lo,os.getloadavg()[0]],
              teacher_resource_source=p.core.sha(p.LEGACY/'teacher/FROZEN.json')),indent=2)+'\n')


if __name__=='__main__':
    while not all((HERE/f'seed_{s}.json').is_file() for s in (501,502)):
        time.sleep(10)
    audit()
