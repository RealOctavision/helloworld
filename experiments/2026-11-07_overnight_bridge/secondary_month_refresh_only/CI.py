"""Paired date bootstrap for the frozen zero/256-label contrast on the common XS suffix."""
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parents[2] / 'side_experiments/2026-11-05_all_services/inventory.json'
CLASSES = json.loads(INVENTORY.read_text())['classes']
C = len(CLASSES)
H = CLASSES.index('google-hangouts')
MONTHS = (202504, 202505)
ROLES = ('teacher_fusion', 'student447_archived')
SEEDS = (501, 502)
SALTS = (1103, 2207, 3313, 4421, 5527)
DRAWS = 1000
EPOCH = date(1970, 1, 1)


def divided(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype='f8'), where=b > 0)


def columns(cms):
    support = cms.sum(2)
    predicted = cms.sum(1)
    diag = cms.diagonal(axis1=1, axis2=2)
    uniform = divided(cms, support[:, :, None])
    natural_svc = divided(2 * diag, support + predicted)
    uniform_svc = divided(2 * uniform.diagonal(axis1=1, axis2=2), uniform.sum(1) + uniform.sum(2))
    tp = diag[:, H]
    total = support.sum(1)
    return np.column_stack((100 * natural_svc.mean(1), 100 * uniform_svc.mean(1),
                            100 * diag.sum(1) / total,
                            100 * divided(tp, predicted[:, H]), 100 * divided(tp, support[:, H]),
                            1e5 * (predicted[:, H] - tp) / total,
                            100 * natural_svc, 100 * uniform_svc))


FIELDS = [
    ('natural', 'all'), ('uniform', 'all'), ('accuracy', 'all'),
    ('hang_precision', 'all'), ('hang_recall', 'all'), ('hang_fp_per_100k', 'all'),
    *[(m, c) for m in ('natural', 'uniform') for c in CLASSES],
]


def scored(day_index, draws, y, pred, w):
    assert pred.dtype.kind in 'iu' and pred.shape == y.shape and np.all((pred >= 0) & (pred < C))
    nday = draws.shape[1]
    daily = np.bincount((day_index * C + y) * C + pred, weights=w, minlength=nday*C*C).reshape(nday, -1)
    return np.concatenate([columns((part @ daily).reshape(-1, C, C))
                           for part in np.array_split(draws, 25)])


def summarize(month, role, seed, mean_delta, salt_points, n, days):
    low, high = np.quantile(mean_delta[1:], [.025, .975], axis=0)
    lo_salt, hi_salt = np.min(salt_points, axis=0), np.max(salt_points, axis=0)
    return [dict(month=month, model=role, seed=str(seed), metric=metric, service=svc,
                 unit='per_100k' if metric == 'hang_fp_per_100k' else 'pp',
                 change=float(mean_delta[0, k]), lower=float(low[k]), upper=float(high[k]),
                 min_salt=float(lo_salt[k]), max_salt=float(hi_salt[k]), dates=days, rows=n,
                 draws=DRAWS)
            for k, (metric, svc) in enumerate(FIELDS)]


def analyze(month):
    rows = []
    with np.load(HERE / f'outcome_{month}.npz') as z:
        day, ids, y, w = [z[k] for k in ('day', 'id', 'y', 'w')]
        y = y.astype('i8')
        assert len(ids) == len(np.unique(ids)) and len(w) == len(day) == len(y) == len(ids)
        assert np.isfinite(w).all() and w.min() > 0 and np.all((y >= 0) & (y < C))
        days, group = np.unique(day, return_inverse=True)
        dates = [date.fromordinal(int(d) + EPOCH.toordinal()) for d in days]
        assert all(d.year * 100 + d.month == month and d.day >= 8 for d in dates)
        rng = np.random.default_rng(2026110700 + month)
        draws = np.vstack((np.ones(len(days)), rng.multinomial(
            len(days), np.full(len(days), 1/len(days)), size=DRAWS)))
        for role in ROLES:
            mean_by_seed, per_salt = [], []
            for seed in SEEDS:
                stem = f'{role}_{seed}_'
                base = z[stem+'0']
                original = scored(group, draws, y, base, w)
                differences = []
                for salt in SALTS:
                    pred = z[stem+str(salt)]
                    np.testing.assert_array_equal(pred == H, base == H)
                    diff = scored(group, draws, y, pred, w) - original
                    np.testing.assert_allclose(diff[:, 3:6], 0, atol=1e-9)
                    differences.append(diff)
                delta = np.mean(differences, axis=0)
                points = np.stack(differences)[:, 0]
                mean_by_seed.append(delta)
                per_salt.append(points)
                rows.extend(summarize(month, role, seed, delta, points, len(ids), len(days)))
            rows.extend(summarize(month, role, 'mean2', np.mean(mean_by_seed, axis=0),
                                  np.mean(per_salt, axis=0), len(ids), len(days)))
    return rows


def report(rows):
    names = {'teacher_fusion': '교사', 'student447_archived': '학생'}
    lines = ['# 첫 주 무작위 256개 라벨의 후반 효과와 날짜 구간', '',
             '같은 모델의 기존 판정에서 월초 256라벨 판정으로 바뀐 차이다. 날짜 구간은 두 모델 시드 및 다섯 구매표를 고정하고, 같은 월 후반 날짜를 1,000번 복원추출한 짝 95% 백분위 구간이다. 구매표 범위는 날짜를 고정하고 같은 표를 사용한 두 시드의 효과를 먼저 평균한 뒤, 구매표 다섯 개 사이의 최솟값과 최댓값을 냈다. 두 값은 서로 다른 불확실성을 보여준다.', '',
             '| 월 | 모델 | 자연 Macro-F1 변화 [날짜 95%] (%p) | 구매표 범위 (%p) | 균등 Macro-F1 변화 [날짜 95%] (%p) | 정확도 변화 [날짜 95%] (%p) |',
             '|---|---|---:|---:|---:|---:|']
    def show(r):
        return f"{r['change']:+.3f} [{r['lower']:+.3f}, {r['upper']:+.3f}]"
    lookup = {(r['month'], r['model'], r['seed'], r['service'], r['metric']): r for r in rows}
    for month in MONTHS:
        for role in ROLES:
            n, u, a = [lookup[month, role, 'mean2', 'all', k] for k in ('natural', 'uniform', 'accuracy')]
            lines.append(f"| {month} | {names[role]} | {show(n)} | {n['min_salt']:+.3f} ~ {n['max_salt']:+.3f} | {show(u)} | {show(a)} |")
    lines += ['', '서비스별 F1도 모든 모델·구매표에 같은 날짜 재표집을 적용해 비교했다. 아래는 두 시드·다섯 구매표 평균으로 일반 F1이 가장 많이 오르거나 내린 서비스다. 53개 서비스를 성능순으로 살펴본 기술통계이며 개별 서비스의 구간에 다중비교 보정을 적용하지 않았다.', '',
              '| 월 | 모델 | 가장 많이 오른 서비스 3개 (%p) | 가장 많이 내린 서비스 3개 (%p) |','|---|---|---|---|']
    for month in MONTHS:
        for role in ROLES:
            ordered = sorted((lookup[month,role,'mean2',c,'natural'] for c in CLASSES),
                             key=lambda r: r['change'])
            def three(part):
                return ', '.join(f"{r['service']} {r['change']:+.2f}" for r in part) or '없음'
            positive = [r for r in reversed(ordered) if r['change']>0.000001][:3]
            negative = [r for r in ordered if r['change']<-.000001][:3]
            lines.append(f'| {month} | {names[role]} | {three(positive)} | {three(negative)} |')
    # Macro-F1 is the simple mean of 53 per-service F1s, so this contribution is additive.
    join = lookup[202505, 'teacher_fusion', 'mean2', 'joinhoney', 'natural']['change']
    total = lookup[202505, 'teacher_fusion', 'mean2', 'all', 'natural']['change']
    with np.load(HERE / 'outcome_202505.npz') as z:
        join_n = int((z['y'] == CLASSES.index('joinhoney')).sum())
    lines += ['', f'5월 교사의 전체 자연 Macro-F1 변화 {total:+.3f}%p 중 '
              f'{join / C:+.3f}%p는 joinhoney 한 클래스에서 나왔다. '
              f'평가 후반의 실제 joinhoney 흐름은 두 시드가 공유하는 {join_n}건이었다. '
              '해당 서비스의 큰 변화가 5월 교사 평균의 상당 부분을 설명한다.']
    lines += ['', '라벨 구매 여부와 관계없이 Hangouts 경보로 분류한 행이 정확히 같아 정밀도·재현율·오탐/10만 변화도 0이었다. 날짜를 독립 블록으로 보는 조건부 구간에는 날짜 간 자기상관, 앞으로 만날 다른 월·기관, 모델을 재학습하거나 첫 주 라벨을 다시 샀을 때의 전체 변동이 포함되지 않는다. [시드별·53개 서비스별 전체 구간](intervals.csv) · [행 출처와 표본 가중치](PROVENANCE.md)']
    (HERE / 'CI.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    result = []
    for month in MONTHS:
        result.extend(analyze(month))
        print(month, 'paired dates complete', flush=True)
    with (HERE/'intervals.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    report(result)
