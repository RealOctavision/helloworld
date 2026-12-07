"""Same-date bootstrap over each panel; use separate month draws for change in a paired effect."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np

import evaluate as ev

H = ev.confirm.HANG
N = 53
REPS = 1000
CONTRASTS = {
    'immediate factorization': {'direct': 1, 'original': -1},
    'factorized recovery': {'rank_kd': 1, 'direct': -1},
    'original architecture extra training': {'full_kd': 1, 'original': -1},
    'recovered factorized minus retrained full': {'rank_kd': 1, 'full_kd': -1},
    'extra recovery under compression': {'rank_kd': 1, 'direct': -1, 'full_kd': -1, 'original': 1},
    'KD versus CE in factorized recovery': {'rank_kd': 1, 'rank_ce': -1},
    'recovered factorized minus original': {'rank_kd': 1, 'original': -1},
    'teacher minus original': {'teacher': 1, 'original': -1},
    'teacher minus recovered factorized': {'teacher': 1, 'rank_kd': -1},
}


def divide(a, b, default=0.0):
    return np.divide(a, b, out=np.full_like(a, default, dtype='f8'), where=b > 0)


def series(cm):
    support = cm.sum(axis=-1)
    diag = cm.diagonal(axis1=-2, axis2=-1)
    uniform = divide(cm, support[..., None])
    ud = uniform.diagonal(axis1=-2, axis2=-1)
    pred = cm.sum(axis=-2)
    total = support.sum(-1)
    tp = diag[:, H]
    fp = pred[:, H] - tp
    return {
        'natural': 100 * divide(2 * diag, support + pred).mean(-1),
        'uniform': 100 * divide(2 * ud, uniform.sum(-1) + uniform.sum(-2)).mean(-1),
        'accuracy': 100 * diag.sum(-1) / total,
        'hang_precision': 100 * divide(tp, pred[:, H], np.nan),
        'hang_recall': 100 * divide(tp, support[:, H], np.nan),
        'hang_fp_per_100k': 1e5 * fp / total,
    }


def paired_interval(tag, name, metric, values, seed):
    rest = values[1:]
    good = rest[np.isfinite(rest)]
    lo, hi = np.quantile(good, [.025, .975]) if len(good) >= 100 else (float('nan'),)*2
    return dict(population=tag, contrast=name, metric=metric, seed=seed,
                unit='per_100k' if metric == 'hang_fp_per_100k' else 'pp',
                change=float(values[0]), day_low=float(lo), day_high=float(hi),
                finite_draws=len(good))


def paired():
    metrics = list(csv.DictReader((ev.HERE / 'scores.csv').open()))
    baseline = {(r['population'], int(r['seed']), r['model']):r for r in metrics}
    results, drifts = [], []
    month_deltas = {}
    for j, pop in enumerate(ev.PANELS):
        data, _ = ev.inputs(pop)
        y = data['y'].astype('i8')
        day, g = np.unique(data['day'], return_inverse=True)
        nday = len(day)
        rng = np.random.default_rng(2026110770+j)
        draws = np.vstack((np.ones(nday,dtype='i8'), rng.multinomial(nday, np.full(nday,1/nday),REPS)))
        all_scores = {}
        for seed in ev.SEEDS:
            with np.load(ev.HERE/f'predictions/{pop}_{seed}.npz') as z:
                np.testing.assert_array_equal(z['id'], data['id'])
                for arm in ('teacher', *ev.ARMS):
                    combined = g*N*N + y*N + z[arm]
                    daily = np.bincount(combined, weights=data['weight'], minlength=nday*N*N).reshape(nday,N*N)
                    blocks = defaultdict(list)
                    for i in range(0,len(draws),40):
                        for k, v in series((draws[i:i+40] @ daily).reshape(-1,N,N)).items():
                            blocks[k].append(v)
                    all_scores[seed,arm] = {key: np.concatenate(vs) for key, vs in blocks.items()}
                    for k, vals in all_scores[seed,arm].items():
                        scale = 1 if k.endswith('100k') else 100
                        np.testing.assert_allclose(vals[0], scale * float(baseline[pop, seed, arm][k]), atol=1e-7)
        for name, terms in CONTRASTS.items():
            for k in all_scores[501, 'original']:
                by_seed = [sum(sign*all_scores[seed, arm][k] for arm, sign in terms.items()) for seed in ev.SEEDS]
                for s, values in zip((*ev.SEEDS,'mean2'),[*by_seed,np.mean(by_seed,axis=0)]):
                    results.append(paired_interval(pop,name,k,values,s))
                    if pop == 'xs_202504':
                        month_deltas[name,k,s] = values
                    if pop == 'xs_202505':
                        drifts.append(paired_interval('XS5 effect minus XS4 effect',name,k,values-month_deltas[name,k,s],s))
        print('paired',pop,'unique days',nday,'draws',REPS,flush=True)
    ev.confirm.write_csv(ev.HERE/'paired.csv',results)
    ev.confirm.write_csv(ev.HERE/'month_interaction.csv',drifts)
    return metrics, results


def report(rows, contrasts):
    labels = {'val202409':'9월 개발','val202411':'11월 개발','xs_202504':'4월 XS','xs_202505':'5월 XS','fresh_s_may':'5월 S'}
    names = {'original':'원 학생','direct':'즉시 rank72','rank_kd':'rank72+800회 KD','full_kd':'원 구조+800회 KD','rank_ce':'rank72+800회 CE','teacher':'결합 교사'}
    fields = ['natural','uniform','accuracy','hang_precision','hang_recall','hang_fp_per_100k']
    r = {(v['population'],int(v['seed']),v['model']):v for v in rows}
    lines = ['# 전체 53종에서 압축 뒤 800회 회복을 적용한 결과','',
             '혼합20 실험에서 나온 방법을 기존 53종 패턴 학생의 실제 가중치에 적용한 별도 탐색이다. 아래는 9·11월 개발 및 여러 번 관측한 4·5월 역사 평가의 결과다. 새 4월 S 및 외부 표본은 이 실험에 사용하지 않았다. 각 조건마다 마지막 한 체크포인트를 사용했고 시험 결과로 조건을 선택하지 않았다. [가중치·입력·훈련 설계](PLAN.md)','',
             '| 평가 | 모델 | 일반 F1 | 균등 F1 | 정확도 | Hangouts 정밀도 | Hangouts 재현율 | 오탐/전체 10만 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for pop in ev.PANELS:
        for arm in ('teacher', *ev.ARMS):
            def fmt(key):
                return f"{mean(float(r[pop,s,arm][key]) for s in ev.SEEDS)*(1 if key.endswith('100k') else 100):.3f}"
            lines.append('| '+' | '.join([labels[pop],names[arm],*[fmt(key) for key in fields]])+' |')
    lines += ['','점수는 시드 501·502의 평균이며, 오탐/10만을 제외한 열은 백분율이다. 구간은 같은 달의 날짜를 짝지어 1,000회 복원추출해 계산했다. 월간 효과 차이는 4월과 5월을 따로 복원추출한 뒤 그 차이를 냈다. 두 학습 시드가 다른 네트워크 환경을 대표하지는 않는다.','',
              '| 평가 | 무엇을 비교했나 | Δ 일반 F1 501 / 502 (%p) | 두 시드 평균 [날짜 95%] |','|---|---|---:|---:|']
    ci = {(v['population'],v['contrast'],v['metric'],v['seed']):v for v in contrasts}
    descriptions = ['즉시 압축 − 원 학생','압축 학생에 800회 KD 추가','원 구조에 800회 KD 추가','같이 800회 KD한 압축 − 원 구조','압축 상태의 추가 회복량(차이의 차이)','압축 상태의 800회 KD − CE','회복한 압축 학생 − 원 학생','교사 − 원 학생','교사 − 회복한 압축 학생']
    for pop in ev.PANELS[2:]:
        for name, korean in zip(CONTRASTS,descriptions):
            a,b,m = [ci[pop,name,'natural',seed] for seed in (*ev.SEEDS,'mean2')]
            lines.append(f"| {labels[pop]} | {korean} | {a['change']:+.3f} / {b['change']:+.3f} | {m['change']:+.3f} [{m['day_low']:+.3f}, {m['day_high']:+.3f}] |")
    lines += ['','각 시드의 TP·FP·정밀도·재현율은 [원점수](scores.csv), 53개 서비스의 가중 F1 및 오탐 출처는 [서비스표](services.csv), 날짜 짝비교는 [전체 구간](paired.csv), 4→5월 변화는 [월간 차이의 차이](month_interaction.csv)에 있다. [평가 행·원 모델 예측 일치 기록](evaluation.json)']
    (ev.HERE/'EVALUATION.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    receipt = ev.read(ev.HERE/'evaluation.json')
    assert ev.sha(ev.HERE/'scores.csv') == receipt['scores']
    rows, intervals = paired()
    report(rows, intervals)
    files = ['scores.csv','services.csv','paired.csv','month_interaction.csv','EVALUATION.md','evaluation.json']
    ev.dump(ev.HERE/'intervals_receipt.json',dict(
        bootstrap_seed_base=2026110770, draws=REPS, inference_panels=ev.PANELS,
        script_sha256=ev.sha(ev.Path(__file__)), output_hashes={f:ev.sha(ev.HERE/f) for f in files}))
