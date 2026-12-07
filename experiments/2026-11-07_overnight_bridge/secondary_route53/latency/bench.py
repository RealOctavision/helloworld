"""Single-flow, jointly randomized timings of actual resident 53-way deployment paths."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
LEGACY = ROOT / 'side_experiments/2026-11-06_specificity53'
sys.path[:0] = [str(LEGACY/'teacher'), str(LEGACY/'students')]
import serve as fusion
import student_predictor
DATA = D/'errors/hangouts53/data'
SEEDS = (501, 502)
ARMS = ('student_only', 'teacher_only', 'route10', 'route25', 'route50', 'route100')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def select_inputs():
    rng = np.random.default_rng(2026110713)
    ids, xs, months = [], [], []
    probabilities = {seed: {'student': [], 'teacher': []} for seed in SEEDS}
    files = []
    for month in (202409, 202411):
        path = DATA/f'val{month}.npz'
        files.append(path)
        with np.load(path) as data:
            weight = data['weight'].astype('f8')
            loc = rng.choice(len(weight), 256, replace=True, p=weight/weight.sum())
            ids.append(data['id'][loc])
            xs.append(data['X'][loc].astype('f4'))
            months.append(np.full(256, month))
            for seed in SEEDS:
                cached = DATA/f'val{month}_{seed}.npz'
                files.append(cached)
                with np.load(cached) as c:
                    np.testing.assert_array_equal(c['id'], data['id'])
                    for role, field in [('student','student447_archived'), ('teacher','teacher_fusion')]:
                        probabilities[seed][role].append(c[field][loc])
    for seed in SEEDS:
        probabilities[seed] = {k:np.concatenate(v) for k,v in probabilities[seed].items()}
    return np.concatenate(ids), np.concatenate(xs), np.concatenate(months), probabilities, files


def top_margin(q):
    two = np.partition(q, -2)[-2:]
    return float(two[1] - two[0])


def live(arm, x, student, teacher, thresholds):
    if arm == 'teacher_only':
        return int(teacher(x)[0].argmax()), True
    q = student(x)[0]
    if arm == 'student_only':
        return int(q.argmax()), False
    ask = arm == 'route100' or top_margin(q) <= thresholds[arm]
    if ask:
        return int(teacher(x)[0].argmax()), True
    return int(q.argmax()), False


def resources(seed):
    deps = read(fusion.O/'evaluation/frozen_registry.json')['models']
    registry = {x['name']:x['runs'][str(seed)] for x in deps}
    t = fusion.PREVIOUS/f'march_refresh/teacher/ppi_march/s{seed}.pt'
    base = {t, ROOT/registry['prior_cape48k']['path']}
    base.update(ROOT/f for f in registry['teacher_ppi']['inference_dependencies'])
    frozen = read(LEGACY/'teacher/FROZEN.json')
    assert all(not a for a,b in frozen['recipe']['changes'])
    assert not registry['prior_cape48k']['inference_dependencies']
    record = read(LEGACY/'students/selected.json')['models']['student447']['runs'][str(seed)]
    s = {Path(record[k]) for k in ('base_path','head_path')}
    assert record['base_parameters'] + record['additional_parameters'] == 595134
    return {'student_files':{str(f.relative_to(ROOT)):f.stat().st_size for f in sorted(s)},
            'teacher_files':{str(f.relative_to(ROOT)):f.stat().st_size for f in sorted(base)},
            'all_unique_weight_file_bytes':sum(f.stat().st_size for f in s|base),
            'source_checks':{str(f.relative_to(ROOT)):sha(f) for f in sorted(base|s)},
            'teacher_nn_params':3504162, 'student_nn_params':595134}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    start = datetime.now(timezone.utc).isoformat()
    cut = HERE.parent/'cutoffs.json'
    thresholds = read(cut)['cutoffs']
    budget = {seed:{f'route{n}':float(thresholds[str(seed)][str(n)]) for n in (10,25,50)}
              for seed in SEEDS}
    ids, x, months, cache, files = select_inputs()
    processes = {}
    checks = []
    refs = {}
    for seed in SEEDS:
        student = student_predictor.make_predictor(seed, {'model':'student447'})
        teacher = fusion.make_predictor(seed)
        processes[seed] = student, teacher
        with torch.inference_mode():
            for role, model in [('student', student), ('teacher', teacher)]:
                pr = model({'X':x})
                ref = cache[seed][role]
                disagreement = int((pr.argmax(1) != ref.argmax(1)).sum())
                checks.append({'seed':seed,'reference':role,'flows':len(x),'top1_mismatches':disagreement,
                               'max_abs_probability_difference':float(np.abs(pr-ref).max())})
                assert disagreement == 0
        qs = cache[seed]['student']
        margin = np.partition(qs, -2, axis=1)
        margin = margin[:, -1] - margin[:, -2]
        for arm in ARMS:
            if arm in ('teacher_only', 'route100'):
                ask = np.ones(len(ids), dtype=bool)
            elif arm == 'student_only':
                ask = np.zeros(len(ids),dtype=bool)
            else:
                ask = margin <= budget[seed][arm]
            refs[seed, arm] = ask, np.where(ask, cache[seed]['teacher'].argmax(1), qs.argmax(1))
    rng = np.random.default_rng(2026110714)
    keys = [(s, a) for s in SEEDS for a in ARMS]
    order = rng.permutation(len(x))
    schedule = np.r_[rng.choice(len(x), 32, replace=False), order]
    samples, load = [], []
    with torch.inference_mode():
        for i, ix in enumerate(schedule):
            if i % 64 == 0:
                load.append({'round':i - 32,'loadavg':list(os.getloadavg())})
            inp = {'X':x[ix:ix+1]}
            for k in rng.permutation(len(keys)):
                seed, arm = keys[k]
                student, teacher = processes[seed]
                t0 = time.perf_counter_ns()
                pred, called = live(arm, inp, student, teacher, budget[seed])
                elapsed = (time.perf_counter_ns() - t0) / 1e6
                expected_call, expected_pred = refs[seed, arm]
                if i >= 32:
                    samples.append(dict(seed=seed,arm=arm,draw=int(ix),month=int(months[ix]),
                                        teacher_called=int(called),latency_ms=elapsed,
                                        routing_ref_match=int(called == expected_call[ix]),
                                        prediction_ref_match=int(pred == expected_pred[ix])))
    result = []
    for seed, arm in keys:
        sub = [r for r in samples if r['arm']==arm and r['seed']==seed]
        times = np.array([r['latency_ms'] for r in sub])
        result.append(dict(seed=seed,arm=arm,n=len(times),teacher_called=sum(r['teacher_called'] for r in sub),
                           mean_ms=float(times.mean()),p50_ms=float(np.median(times)),
                           p95_ms=float(np.quantile(times,.95)),
                           block_p50_min=float(min(np.median(x) for x in np.array_split(times,4))),
                           block_p50_max=float(max(np.median(x) for x in np.array_split(times,4))),
                           call_mismatches=sum(1-r['routing_ref_match'] for r in sub),
                           class_mismatches=sum(1-r['prediction_ref_match'] for r in sub)))
    write_csv(HERE/'latency.csv', result)
    write_csv(HERE/'paired_calls.csv', samples)
    receipt = dict(start_utc=start,end_utc=datetime.now(timezone.utc).isoformat(),
                   source={'script':sha(__file__),'protocol':sha(HERE/'PLAN.md'),'cutoffs':sha(cut),
                           **{str(f.relative_to(ROOT)):sha(f) for f in files}},
                   role_checks=checks,resources={s:resources(s) for s in SEEDS},
                   lock_policy='Only two retrospective development months used; no test or external rows read.',
                   input_sha=hashlib.sha256(ids.tobytes()).hexdigest(),rows=len(ids),unique_ids=len(np.unique(ids)),
                   python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),
                   intrathreads=torch.get_num_threads(),interthreads=torch.get_num_interop_threads(),
                   logical_cpus=os.cpu_count(),load=load,results_sha=sha(HERE/'latency.csv'),
                   traces_sha=sha(HERE/'paired_calls.csv'))
    (HERE/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,indent=1))


if __name__=='__main__':
    main()
