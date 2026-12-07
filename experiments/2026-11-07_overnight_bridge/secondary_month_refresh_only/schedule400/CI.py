"""Matched May-day and matched label-draw contrasts for the fixed April schedules."""
import csv
import hashlib
import json
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('paid_label_ci', HERE.parent / 'CI.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

C = base.C
SEEDS = base.SEEDS
SALTS = (91103, 92207, 93313, 94421, 95527)
ROLES = base.ROLES
ARMS = ('front', 'weekly', 'late')
CONTRASTS = [('weekly', 'front'), ('late', 'front'), ('weekly', 'late'),
             ('front', 'zero'), ('weekly', 'zero'), ('late', 'zero')]
METRICS = ('natural', 'uniform', 'accuracy', 'hang_precision', 'hang_recall', 'hang_fp_per_100k')
KOREAN = {'teacher_fusion': '교사', 'student447_archived': '학생', 'front': '월초',
          'weekly': '매주', 'late': '월말', 'zero': '0라벨'}


def csvrows(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE / name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def leave_one_shift(y, pred, w):
    """Exact natural macro-F1 change when each individual row is removed."""
    cm = np.bincount(y*C + pred, weights=w, minlength=C*C).reshape(C, C)
    num = 2 * cm.diagonal()
    den = cm.sum(0) + cm.sum(1)
    f = base.divided(num, den)
    # An erroneous prediction affects the denominators of its true and predicted classes.
    shift = base.divided(num[y], den[y]-w) - f[y] + base.divided(num[pred], den[pred]-w) - f[pred]
    ok = y == pred
    c = y[ok]
    # For a correct prediction both the numerator and the denominator fall by 2w.
    shift[ok] = base.divided(num[c]-2*w[ok], den[c]-2*w[ok]) - f[c]
    return 100 * shift / C


def verify_shift(y, p, w, shift):
    cm = np.bincount(y*C+p, weights=w, minlength=C*C).reshape(C, C)
    original = base.columns(cm[None])[0,0]
    for idx in np.unique([0, len(y)-1, np.abs(shift).argmax(), w.argmax()]):
        new = cm.copy()
        new[y[idx], p[idx]] -= w[idx]
        actual = base.columns(new[None])[0,0] - original
        np.testing.assert_allclose(shift[idx], actual, atol=1e-9)


def split_intervals(values, points):
    low, high = np.quantile(values[1:], [.025, .975], axis=0)
    return (values[0], low, high, points.min(axis=0), points.max(axis=0), (points>1e-10).sum(axis=0))


def summarize(role, seed, contrast, days, ids, y, weights, raw, points, row_shift):
    ident = dict(model=role, seed=seed, contrast=contrast)
    effect, low, high, smin, smax, positive = split_intervals(raw, points)
    intervals = []
    for i, metric in enumerate(METRICS):
        intervals.append(dict(**ident, metric=metric, unit='per100k' if i==5 else 'pp',
                              change=effect[i], lower=low[i], upper=high[i],
                              salt_min=smin[i], salt_max=smax[i], salts_positive=int(positive[i]),
                              n=len(ids), days=len(days), boot=base.DRAWS))
    sensitivity = []
    def add(kind, metric, item, full, val, **extras):
        row = dict(**ident, kind=kind, metric=metric, omitted=item, full_delta=full,
                   delta_with_omission=val, change_due_to_omission=val-full,
                   lower='', upper='', support='', weight='', truth='', weight_percentile='',
                   matched_pairs='', changed_pairs='', corrected_pairs='', harmed_pairs='')
        row.update(extras)
        sensitivity.append(row)
    for j, metric in enumerate(('natural','uniform')):
        first = 6+j*C
        # Keep all 53-class predictions and observations. Only omit one F1 term in the average.
        removal = (C*raw[:,j:j+1] - raw[:,first:first+C])/(C-1)
        q = np.quantile(removal[1:], [.025, .975], axis=0)
        for i, name in enumerate(base.CLASSES):
            add('omit_service_F1_term', metric, name, effect[j], removal[0,i],
                lower=q[0,i], upper=q[1,i], support=int((y==i).sum()))
    for kind, ix in [('omit_single_flow_min', int(row_shift.argmin())),
                     ('omit_single_flow_max', int(row_shift.argmax()))]:
        add(kind, 'natural', int(ids[ix]), effect[0], effect[0]+row_shift[ix],
            support=1, weight=float(weights[ix]), truth=base.CLASSES[y[ix]])
    return intervals, sensitivity


def analyze(y, ids, day, w, z):
    days, group = np.unique(day, return_inverse=True)
    dates = [base.date.fromordinal(base.EPOCH.toordinal()+int(d)) for d in days]
    assert all(d.year == 2025 and d.month == 5 for d in dates)
    assert len(ids)==len(np.unique(ids)) and np.isfinite(w).all() and w.min()>0
    nd = len(days)
    rng = np.random.default_rng(20261107400)
    draws = np.vstack((np.ones(nd), rng.multinomial(nd, np.full(nd,1/nd), size=base.DRAWS)))
    intervals, sensitivity, audit = [], [], {}
    for role in ROLES:
        aggregate = {}
        for seed in SEEDS:
            stem = f'{role}_{seed}_'
            zero = z[stem+'zero']
            scores, shifts = {}, {}
            inputs = [('zero',0,zero)] + [(arm,salt,z[f'{stem}{arm}_{salt}']) for arm in ARMS for salt in SALTS]
            for arm,salt,pred in inputs:
                np.testing.assert_array_equal(pred==base.H, zero==base.H)
                scores[arm,salt] = base.scored(group, draws, y, pred, w)
                shifts[arm,salt] = leave_one_shift(y, pred, w)
                verify_shift(y, pred, w, shifts[arm,salt])
                audit[role,seed,arm,salt] = scores[arm,salt][0]
            for a,b in CONTRASTS:
                label = a+'-'+b
                diff = np.array([scores[a,s]-scores[b,s if b!='zero' else 0] for s in SALTS])
                d = diff.mean(0)
                points = diff[:,0,:]
                row_shift = np.mean([shifts[a,s]-shifts[b,s if b!='zero' else 0] for s in SALTS],axis=0)
                np.testing.assert_allclose(d[:,3:6],0,atol=1e-8)
                r,s = summarize(role,seed,label,days,ids,y,w,d,points,row_shift)
                intervals.extend(r)
                sensitivity.extend(s)
                aggregate.setdefault(label,[]).append((d,points,row_shift))
        for label, runs in aggregate.items():
            d, points, shift = [np.mean(items,axis=0) for items in zip(*runs)]
            r,s = summarize(role,'mean2',label,days,ids,y,w,d,points,shift)
            intervals.extend(r)
            sensitivity.extend(s)
    prediction = {k:z[k] for k in z.files if k.startswith(ROLES)}
    by_id = {int(v): i for i, v in enumerate(ids)}
    sorted_weight = np.sort(w)
    for row in sensitivity:
        if not row['kind'].startswith('omit_single_flow'):
            continue
        ix = by_id[int(row['omitted'])]
        a,b = row['contrast'].split('-')
        seeds = SEEDS if row['seed']=='mean2' else [row['seed']]
        pairs = []
        for seed in seeds:
            for salt in SALTS:
                head = f"{row['model']}_{seed}_"
                pa = prediction[f'{head}{a}_{salt}'][ix]
                pb = prediction[f'{head}{b}_{salt}' if b!='zero' else head+'zero'][ix]
                pairs.append((pa,pb))
        truth = y[ix]
        row.update(weight_percentile=100*np.searchsorted(sorted_weight,w[ix],side='right')/len(w),
                   matched_pairs=len(pairs), changed_pairs=sum(a!=b for a,b in pairs),
                   corrected_pairs=sum(a==truth and b!=truth for a,b in pairs),
                   harmed_pairs=sum(b==truth and a!=truth for a,b in pairs))
    return intervals, sensitivity, audit


def report(intervals,sensitivity):
    ix = {(r['model'],r['seed'],r['contrast'],r['metric']):r for r in intervals}
    lines = ['# 4월 라벨 400개를 어느 시점에 모으면 5월 성능이 달라지는가', '',
             '각 값은 동일한 5월 XS 흐름·모델 시드·구매표에서 앞에 적힌 방식의 점수에서 뒤 방식의 점수를 뺀 차이다. 같은 날짜를 모든 판정에 함께 뽑아 1,000회 복원추출했다. 구간 안에서는 관측한 모델 시드와 다섯 구매표를 고정했다. 다섯 표에 따른 변동은 범위와 양수 횟수로 따로 표시했다. 4·5월 결과가 연구 과정에서 이미 노출되었으므로 이 표는 과거 모사 결과다.', '',
             '| 비교 | 모델 | 자연 Macro-F1 변화 [날짜 95%] (%p) | 구매표 범위 (%p) | 양수/5 | 균등 Macro-F1 변화 [날짜 95%] (%p) | 정확도 변화 (%p) |',
             '|---|---|---:|---:|---:|---:|---:|']
    def cell(r):
        return f"{r['change']:+.3f} [{r['lower']:+.3f}, {r['upper']:+.3f}]"
    for a,b in CONTRASTS:
        for role in ROLES:
            n,u,acc = [ix[role,'mean2',a+'-'+b,k] for k in ('natural','uniform','accuracy')]
            lines.append(f"| {KOREAN[a]} − {KOREAN[b]} | {KOREAN[role]} | {cell(n)} | {n['salt_min']:+.3f} ~ {n['salt_max']:+.3f} | {n['salts_positive']}/5 | {cell(u)} | {acc['change']:+.3f} |")
    lines += ['', '### 주별 − 월초 대조는 한 서비스나 한 흐름에 얼마나 좌우됐나', '']
    for role in ROLES:
        target = [r for r in sensitivity if r['model']==role and r['seed']=='mean2'
                  and r['contrast']=='weekly-front' and r['metric']=='natural']
        classes = [r for r in target if r['kind']=='omit_service_F1_term']
        most = max(classes, key=lambda r: abs(r['change_due_to_omission']))
        lo,hi = [next(r for r in target if r['kind']==kind)
                 for kind in ('omit_single_flow_min','omit_single_flow_max')]
        largest = max((lo,hi), key=lambda r: abs(r['change_due_to_omission']))
        lines.append(f"- {KOREAN[role]}의 전체 변화는 {most['full_delta']:+.3f}%p다. "
                     f"평균에서 {most['omitted']} 항(실제 {most['support']:,}행)을 제외하면 "
                     f"{most['delta_with_omission']:+.3f}%p가 된다. 서비스 한 항씩 빠뜨린 53개 경우의 범위는 "
                     f"{min(r['delta_with_omission'] for r in classes):+.3f}~{max(r['delta_with_omission'] for r in classes):+.3f}%p였다. "
                     f"쌍으로 평가 행 하나를 빠뜨리는 모든 경우의 범위는 {lo['delta_with_omission']:+.3f}~{hi['delta_with_omission']:+.3f}%p다. "
                     f"가장 영향이 큰 행의 실제 서비스는 {largest['truth']}, 원 가중치는 {largest['weight']:.3f}였다. "
                     f"두 시드 × 다섯 표의 10쌍에서 이 행은 월초보다 주별에서 정답으로 바뀐 경우 {largest['corrected_pairs']}회, "
                     f"오답으로 바뀐 경우 {largest['harmed_pairs']}회였다.")
    lines += ['', '서비스 제외는 53개 전체 라벨로 내린 판정을 그대로 두고 F1 평균에서 해당 클래스의 항 하나만 빼서 계산한다. 반면 개별 흐름 제외는 각 시드·구매표·판정 양쪽의 가중 혼동행렬에서 같은 실제 행을 뺀 다음 Macro-F1을 다시 계산한다. 두 방식의 해석이 다르다. Hangouts 경보는 모든 조건에서 정확히 같았다. 이 날짜 구간은 새 월·기관·재학습 및 새로운 라벨 구매에서의 변동을 포함하지 않는다. [개별 시드·구매표 범위](intervals.csv) · [서비스 및 흐름별 영향](sensitivity.csv) · [사전 등록](PLAN.md)']
    (HERE/'CI.md').write_text('\n'.join(lines)+'\n')



def verify_point_tables(audit):
    overall = csvrows('scores.csv')
    services = csvrows('services.csv')
    cols = ('natural','uniform','accuracy','H_precision','H_recall','H_FP_per_100k')
    assert len(overall)==len(audit) and len(services)==len(audit)*C
    def key(r):
        arm = r['policy']
        return r['model'], int(r['seed']), arm, 0 if arm=='zero' else int(r['salt'])
    seen = set()
    for r in overall:
        k = key(r)
        assert k not in seen
        seen.add(k)
        np.testing.assert_allclose(audit[k][:6], [float(r[c]) for c in cols], atol=5e-8,rtol=0)
    seen = set()
    for r in services:
        k, i = key(r), int(r['service_index'])
        assert (k,i) not in seen and r['service']==base.CLASSES[i]
        seen.add((k,i))
        np.testing.assert_allclose(audit[k][[6+i,6+C+i]], [float(r['natural_F1']),float(r['uniform_F1'])],
                                   atol=5e-8,rtol=0)


if __name__=='__main__':
    assert (HERE/'PLAN.md').exists()
    receipt = json.loads((HERE/'scoring.json').read_text())
    for name, expected in {**receipt['files'], 'PLAN.md': receipt['registered']}.items():
        with (HERE/name).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest()==expected, name
    with np.load(HERE/'outcome.npz') as z:
        rows,sens,audit=analyze(z['y'].astype('i8'),z['id'],z['day'],z['w'],z)
    verify_point_tables(audit)
    write('intervals.csv',rows)
    write('sensitivity.csv',sens)
    report(rows,sens)
