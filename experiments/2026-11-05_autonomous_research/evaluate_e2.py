"""Fixed E2 CPU readout, GPU parity, date-cluster contrasts and E4 comparison.

No training, selection or protocol mutation. New outputs are isolated by run.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse, csv, hashlib, json, platform, time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from models import Student

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ['uniform_macro_f1', 'macro_f1', 'accuracy', 'balanced_accuracy']
MONTHS = ['202501', '202504', '202505']


def read(p): return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def dump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)
def load(p):
    with np.load(p, allow_pickle=False) as d: return {k: d[k] for k in d.files}
def csvsave(p, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
def save_npz(p, **a):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.npz.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f, **a)
    tmp.replace(p)
def absolute(p):
    p = Path(p).expanduser(); return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def from_cm(cm):
    cm = np.asarray(cm, dtype='f8')
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=support + predicted > 0)
    eq = np.divide(cm, support[..., :, None], out=np.zeros_like(cm), where=support[..., :, None] > 0)
    eqtp = np.diagonal(eq, axis1=-2, axis2=-1)
    eqden = eq.sum(-1) + eq.sum(-2)
    eqf1 = np.divide(2 * eqtp, eqden, out=np.zeros_like(tp), where=eqden > 0)
    return dict(uniform_macro_f1=eqf1.mean(-1), macro_f1=f1.mean(-1),
                accuracy=tp.sum(-1) / np.maximum(cm.sum((-1, -2)), 1),
                balanced_accuracy=eqtp.mean(-1))


def metrics(y, logits=None, predicted=None):
    if predicted is None: predicted = logits.argmax(1)
    cm = np.bincount(y * 20 + predicted, minlength=400).reshape(20, 20)
    base = {k: float(v) for k, v in from_cm(cm).items()}
    tp = cm.diagonal(); support = cm.sum(1); pp = cm.sum(0)
    precision = np.divide(tp, pp, out=np.zeros(20), where=pp > 0)
    recall = np.divide(tp, support, out=np.zeros(20), where=support > 0)
    f1 = np.divide(2 * tp, support + pp, out=np.zeros(20), where=support + pp > 0)
    eq = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float), where=support[:, None] > 0)
    den = eq.sum(0) + eq.sum(1)
    eqf1 = np.divide(2 * eq.diagonal(), den, out=np.zeros(20), where=den > 0)
    out = dict(n=len(y), **base, confusion=cm.tolist(), class_support=support.tolist(),
               precision=precision.tolist(), recall=recall.tolist(), per_class_f1=f1.tolist(),
               per_class_uniform_f1=eqf1.tolist())
    if logits is not None:
        z = logits.astype('f8'); z -= z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        out['nll'] = float(-logp[np.arange(len(y)), y].mean())
    return out


@torch.inference_mode()
def infer(model, x, batch=512):
    a = np.empty((len(x), 20), dtype='f4')
    for off in range(0, len(x), batch):
        z = model(torch.as_tensor(x[off:off + batch], dtype=torch.float32)).cpu().numpy()
        if not np.isfinite(z).all(): raise ValueError('Nonfinite inference output')
        a[off:off + len(z)] = z
    return a


def get_model(checkpoint, classes):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if any(not torch.isfinite(v).all() for v in state['model'].values()):
        raise ValueError('Nonfinite checkpoint')
    m = Student(len(classes)); m.load_state_dict(state['model'], strict=True)
    m.eval().requires_grad_(False)
    return m, state


def parity(model, fit, val, out):
    stored = load(fit / 'validation_predictions.npz')
    if not np.array_equal(stored['id'], val['id']) or not np.array_equal(stored['y'], val['y']):
        raise ValueError('GPU validation row identity mismatch')
    z = infer(model, val['X']); old = stored['logits']
    if not np.isfinite(old).all(): raise ValueError('Nonfinite GPU logits')
    pred, op = z.argmax(1), old.argmax(1)
    delta = np.abs(z.astype('f8') - old.astype('f8'))
    score, original = metrics(val['y'], z), metrics(val['y'], old)
    # Independent weighted-confusion/sklearn check of the shared E4 metric definition.
    from sklearn.metrics import f1_score
    counts = np.bincount(val['y'], minlength=20)
    weighted = f1_score(val['y'], pred, labels=np.arange(20), average='macro',
                        sample_weight=1. / counts[val['y']], zero_division=0)
    if not np.isclose(weighted, score['uniform_macro_f1'], atol=1e-12):
        raise ValueError('Independent uniform-F1 calculation mismatch')
    r = dict(job=fit.name, n=len(pred), max_abs_logit_difference=float(delta.max()),
             mean_abs_logit_difference=float(delta.mean()), argmax_disagreements=int((pred != op).sum()),
             gpu_prediction_sha256=sha(fit / 'validation_predictions.npz'),
             all_logits_finite=True, independent_weighted_f1_check=True,
             cpu_metrics={k: score[k] for k in METRICS}, gpu_metrics={k: original[k] for k in METRICS},
             metric_differences_pp={k: 100 * (score[k] - original[k]) for k in METRICS})
    p = out / fit.name / 'march_late_validation' / 'predictions.npz'
    save_npz(p, id=val['id'], y=val['y'], logits=z, predicted_label=pred.astype('u1'), day=val['day'])
    r['cpu_prediction_sha256'] = sha(p)
    dump(p.parent / 'parity.json', r)
    return r, score, z


@torch.inference_mode()
def benchmark(model, x):
    for i in range(10): model(x[i:i + 1])
    samples = []
    for _ in range(2):
        for i in range(len(x)):
            t = time.perf_counter_ns(); model(x[i:i + 1]); samples.append((time.perf_counter_ns() - t) / 1e6)
    return dict(component='resident_student_forward', n=len(samples), median_ms=float(np.median(samples)),
                p95_ms=float(np.quantile(samples, .95)), mean_ms=float(np.mean(samples)),
                parameters=sum(p.numel() for p in model.parameters()),
                parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))


def daily_cms(y, p, day):
    days, index = np.unique(day, return_inverse=True)
    cm = np.bincount(index * 400 + y * 20 + p, minlength=len(days) * 400).reshape(len(days), 20, 20)
    return days, cm


def bootstrap_population(pop, entries, draws, seed):
    # Entries are paired by actual row ID/day; fit seeds remain fixed, never resampled.
    day = entries[0]['day']; y = entries[0]['y']; ids = entries[0]['id']
    for e in entries:
        if not (np.array_equal(e['day'], day) and np.array_equal(e['y'], y) and np.array_equal(e['id'], ids)):
            raise ValueError('Paired bootstrap population mismatch')
    days = np.unique(day)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(pop) if pop.isdigit() else 3]))
    weights = rng.multinomial(len(days), np.ones(len(days)) / len(days), size=draws)
    cache = {}
    for e in entries:
        _, daily = daily_cms(y, e['pred'], day)
        cms = np.tensordot(weights, daily, axes=(1, 0))
        vals = from_cm(cms)
        key = (e['method'], e['period'], e['seed'])
        cache[key] = (e['score'], vals)
    pairs = []
    for a, b in [('march', 'january'), ('q1mix', 'january'), ('q1mix', 'march')]:
        pairs.append(('student_ce', a, 'student_ce', b, f'{a}_minus_{b}'))
    for period in ['january', 'march', 'q1mix']:
        for method in ['public448_1nn', 'public448_linear']:
            if (method, period, 401) in cache and (method, period, 402) in cache:
                pairs.append((method, period, 'student_ce', period, f'{method}_minus_student_{period}'))
    rows = []
    for am, ap, bm, bp, label in pairs:
        for metric in METRICS:
            differences, point = [], []
            for modelseed in [401, 402]:
                aa, ab = cache[am, ap, modelseed]; ba, bb = cache[bm, bp, modelseed]
                differences.append(ab[metric] - bb[metric]); point.append(aa[metric] - ba[metric])
            delta = 100 * np.mean(differences, axis=0)
            lo, hi = np.quantile(delta, [.025, .975])
            rows.append(dict(population=pop, comparison=label, metric=metric,
                             mean_seed_difference_pp=float(100 * np.mean(point)),
                             conditional_day_bootstrap_low95_pp=float(lo), conditional_day_bootstrap_high95_pp=float(hi),
                             positive_seed_count=int(np.sum(np.asarray(point) > 0)),
                             seed_differences_pp=[100 * v for v in point], days=len(days), repetitions=draws,
                             unit='original dataset local-day cluster; paired across all fixed models',
                             scope='Conditional on these two fitted seeds and this month; days treated exchangeably; no multiple-comparison correction or independent future-environment uncertainty.'))
    return rows


def aggregate(records):
    groups = defaultdict(list)
    for r in records: groups[r['period'], r['population']].append(r)
    rows = []
    for (period, pop), rr in groups.items():
        r = dict(period=period, method='student_ce', population=pop, seeds=[q['seed'] for q in rr], n=rr[0]['n'])
        for k in METRICS:
            vals = np.asarray([q[k] for q in rr]); r[k + '_mean'] = float(vals.mean()); r[k + '_sd'] = float(vals.std(ddof=1))
        rows.append(r)
    return rows


def integrated_costs(summary):
    frozen = read(HERE / 'frozen_update/summary.json')
    updates = {r['support']: r for r in frozen['updates']}
    rows = []
    for r in summary['benchmarks']:
        rows.append(dict(period=r['period'], seed=r['seed'], method='student_ce',
                         median_ms=r['median_ms'], p95_ms=r['p95_ms'],
                         predictor_parameter_bytes=r['parameter_bytes'],
                         extra_support_vector_bytes=0, public_encoder_required=False))
    for r in frozen['benchmarks']:
        if r['component'] not in ['end_to_end_1nn', 'end_to_end_linear']: continue
        support = r['support']; u = updates[support]
        method = 'public448_1nn' if r['component'] == 'end_to_end_1nn' else 'public448_linear'
        rows.append(dict(period=support.split('_')[1], seed=int(support.rsplit('s', 1)[1]), method=method,
                         median_ms=r['median_ms'], p95_ms=r['p95_ms'],
                         predictor_parameter_bytes=u['linear_parameter_bytes'] if method.endswith('linear') else 0,
                         extra_support_vector_bytes=u['support_embedding_bytes'] if method.endswith('1nn') else 0,
                         public_encoder_required=True))
    return rows


def make_report(summary, out, previous):
    report = ROOT / 'reports/2026-11-05_autonomous_research/e2_temporal_comparison.md'
    summaries = []
    if previous and previous.exists() and previous.resolve() != (out / 'summary.json').resolve(): summaries.append(read(previous))
    summaries.append(summary)
    lines = ['# E2: 최근성·시기 혼합의 동일 fitting 예산 비교', '',
             'January / March / Q1 혼합을 같은19서비스 각200개+Hangouts47개, 총3,847개와2개 seed로 비교했다. 같은 학생 초기화·batch128·jitter·가중치γ=1·update 예산을 사용했다. 총 라벨 접근에는55,089개 검증 및 기간별 정제 라벨이 추가되므로 총 annotation 예산3,847개라는 주장은 하지 않는다.', '',
             '최대30개 PPI를 사용하며 시간 crop은 없다. 늦은3월 검증은 checkpoint 선택 자료다. 1·4·5월은 프로젝트에서 이미 관찰한 고정 탐색 평가이며 새로운 blind test가 아니다.', '',
             '고정 query는1월14,344행,4월234,763행,5월231,584행 전체다. 기존 입력 제외·표집으로 정의한 평가집합이며 원월의 모든raw flow를 뜻하지 않는다. 자연F1/accuracy도 이집합 안의 빈도에 대한 값이다.', '',
             '## 학습량별 결과', '',
             '각 수치는2seed 평균±표본표준편차의 서비스 균등 사전 Macro-F1(%). SD는 신뢰구간이 아니다. 자연 Macro-F1·accuracy·서비스별 precision/recall/F1·support·혼동행렬은 원본 CSV/JSON에 함께 보존했다.', '']
    for s in summaries:
        label = str(s['maximum_updates'])
        lines += [f'### {label}update 독립 schedule', '',
                  '| fitting 시기 | 3월말 선택 검증 | 1월 평가 | 4월 평가 | 5월 평가 |', '|---|---:|---:|---:|---:|']
        lookup = {(r['period'], r['population']): r for r in s['aggregate_results']}
        for period in ['january', 'march', 'q1mix']:
            vals = []
            for pop in ['march_late_validation'] + MONTHS:
                r = lookup[period, pop]; vals.append(f"{100*r['uniform_macro_f1_mean']:.2f} ± {100*r['uniform_macro_f1_sd']:.2f}")
            lines.append('| ' + ' | '.join([period] + vals) + ' |')
        def f(period, population): return 100 * lookup[period, population]['uniform_macro_f1_mean']
        lines += ['', f"이 schedule에서 March−January의4/5월 차이는 {f('march','202504')-f('january','202504'):+.2f}/{f('march','202505')-f('january','202505'):+.2f}pp, Q1혼합−March는 {f('q1mix','202504')-f('march','202504'):+.2f}/{f('q1mix','202505')-f('march','202505'):+.2f}pp다.",
                  f"과거1월 평가도 함께 보면 January/March/Q1혼합은 {f('january','202501'):.2f}/{f('march','202501'):.2f}/{f('q1mix','202501'):.2f}%다. 최근 기간에 맞춘 모델의 이후월 성능과 이전 분포 보존 사이에 교환이 있는지 판단해야 한다. 이 과거 월 재평가 자체는 운영에서의 망각률을 측정한 것은 아니다.", '']
        lines += ['', '학습 적합과 선택 시점:', '',
                  '| fit | 선택update | 완료update | 선택모델 학습 균등F1 | 학습accuracy | fit초 |', '|---|---:|---:|---:|---:|---:|']
        for r in s['training']:
            lines.append(f"| {r['job']} | {r['selected_updates']} | {r['completed_updates']} | {100*r['train_uniform_f1']:.2f} | {100*r['train_accuracy']:.2f} | {r['fit_seconds']:.2f} |")
        if s['maximum_updates'] == 3000:
            lines += ['', '**3000update의 낮은 학습 적합은 남은 제한이다.** 시기 효과를 이 schedule에서 관찰한 것이며 충분한 최적화의 상한은 아니다. E4가 더 높더라도 최종적인 학생/표현 승패를 선언하지 않는다. 10000update 실험은 미래 readout 전의 선언 규칙으로 모든 조건을 초기값에서 별도 실행하며,3000에서 그대로 이어 학습한 모델이 아니다.', '']
    lines += ['## CPU/GPU 수치 대응', '',
              '동일한 공통검증55,089행 전체에서 CUDA2.11 저장 logits와 CPU2.14 재추론을 비교했다. CPU2threads·NNPACKoff·FP32이며 원 checkpoint를 바꾸지 않았다.', '',
              '| fit | argmax차이 | 최대logit절대차 | 균등F1차이(pp) |', '|---|---:|---:|---:|']
    for r in summary['parity']:
        lines.append(f"| {r['job']} | {r['argmax_disagreements']} | {r['max_abs_logit_difference']:.8g} | {r['metric_differences_pp']['uniform_macro_f1']:.7f} |")
    lines += ['', '모든검사 logits와 checkpoint tensor는유한했다. 독립적인 sample-weighted sklearn F1로 균등 지표 계산도 대조했다. 수치차이가 작다는 것은 모든 하드웨어에서 bitwise 재현된다는 뜻이 아니다.', '',
              '## 같은 라벨을 쓴 공개 동결 표현 갱신과의 비교', '',
              'E4의 fitting source hash가 E2와같고 query ID/y가정확히같은지확인했다. 아래는현재추가로회수한학습량과공개448D support/head의고정비교다. 하이퍼파라미터선택이나승자선택을위한표가아니다.', '',
              '| 시기 | 방법 | 4월 균등F1 | 5월 균등F1 |', '|---|---|---:|---:|']
    for r in summary['integrated_aggregates']:
        if r['population'] == '202504':
            other = next(q for q in summary['integrated_aggregates'] if q['period'] == r['period'] and q['method'] == r['method'] and q['population'] == '202505')
            lines.append(f"| {r['period']} | {r['method']} | {100*r['uniform_macro_f1_mean']:.2f} | {100*other['uniform_macro_f1_mean']:.2f} |")
    lines += ['', '공개 encoder가 필요한1NN/선형head와 작은 학생 단독의 추론 자원은 다르다. E4의 선형층C=1과cosine1NN은 고정 설정이며 최적 성능 상한이 아니다.', '',
              '## 대응 차이와 날짜 단위의 불확실성', '',
              '같은 월의 원 데이터 local-day를 묶어 복원 추출하고 같은 날짜 가중치를 모든 모델·두 seed에 공유한2000회 paired cluster bootstrap이다. 매 draw에서 혼동행렬로 F1을 다시 계산한 뒤 고정된 두 학습seed의 대응 차이를 평균했다. 개별 flow를 독립 추출한 구간이 아니다.', '',
              '| 월 | 비교 | 균등F1차이(pp) | 조건부95%구간 | 양의차이seed |', '|---|---|---:|---:|---:|']
    for r in summary['paired_day_bootstrap']:
        if r['metric'] == 'uniform_macro_f1' and r['population'] in ['202504', '202505']:
            lines.append(f"| {r['population']} | {r['comparison']} | {r['mean_seed_difference_pp']:+.2f} | [{r['conditional_day_bootstrap_low95_pp']:+.2f}, {r['conditional_day_bootstrap_high95_pp']:+.2f}] | {r['positive_seed_count']}/2 |")
    lines += ['', '**이 구간은 현재2개 학습seed와 기존 평가월에 조건부이며 날짜의 독립·교환가능성을 근사한다.** 같은 호스트·서비스·수집계통의 의존, 전체 재학습seed, 새환경·미래월, 다중비교 보정은 포함하지 않는다. 희귀class가 없으면 고정20class를 유지하며0으로 계산한다. 새로운 독립 확증이나 유의성 확정으로 부르지 않는다.', '',
              '## 실행 비용과 근거', '',
              '학생 비용은 공통March 검증의 각class 첫5개=100query, warmup10회,2round의 resident CPU forward다. 모델 내부 전처리를 포함하며 패킷 도착 대기·disk·tensor 준비·RSS는 제외한다. E4와 같은CPU2thread/NNPACKoff이며 host의 다른 부하는 완전히 배제하지 못했다.', '',
              '| fit | median ms | p95 ms | parameter KiB |', '|---|---:|---:|---:|']
    for r in summary['benchmarks']:
        lines.append(f"| {r['job']} | {r['median_ms']:.5f} | {r['p95_ms']:.5f} | {r['parameter_bytes']/1024:.2f} |")
    costs = integrated_costs(summary)
    csvsave(out / 'integrated_e4_costs.csv', costs)
    lines += ['', '같은 resident-query 계약의 E4 비용과 나란히 놓은 두seed 평균이다. 1NN/선형층은 encoder 실행을 포함한다. 측정 시점은 서로 달라 작은 지연 차이를 확정적 우위로 해석하지 않는다.', '',
              '| 시기 | 방법 | 평균median ms | 평균p95 ms | predictor KiB | 추가지원 MiB | 공개encoder 필요 |',
              '|---|---|---:|---:|---:|---:|---|']
    for period in ['january', 'march', 'q1mix']:
        for method in ['student_ce', 'public448_1nn', 'public448_linear']:
            rr = [r for r in costs if r['period'] == period and r['method'] == method]
            avg = lambda k: float(np.mean([r[k] for r in rr]))
            lines.append(f"| {period} | {method} | {avg('median_ms'):.5f} | {avg('p95_ms'):.5f} | {avg('predictor_parameter_bytes')/1024:.2f} | {avg('extra_support_vector_bytes')/1024**2:.3f} | {'예' if rr[0]['public_encoder_required'] else '아니오'} |")
    lines += ['', 'predictor와지원벡터 열은 공개encoder의가중치·프로세스RSS를포함하지 않는다. 1NN의ID/label저장도 별도다. 학생은FP32모델파라미터, 선형층은E4에서실제로저장한FP64계수의tensor bytes다. 전체메모리비교로 혼동하지 않는다.']
    lines += ['', f"이번 출력: `{out.relative_to(ROOT)}`. evaluation_plan.json에checkpoint/input/code hash, predictions/*에전체20logits·ID/y/day·예측, metrics.json에class별지표와 혼동행렬, 결과/대응차이/통합CSV를 보존했다.", '',
              '현재 순위는 관찰한 결과다. 저라벨KD의 성공, 최근성만의 인과효과, 운영SLA, 미지서비스 거절, 실제 앱행동 분류의 해결을 의미하지 않는다.']
    report.write_text('\n'.join(lines) + '\n')


def run(args):
    checkpoint_dir, out = absolute(args.checkpoint_dir), absolute(args.results_out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = read(checkpoint_dir / 'protocol_snapshot.json')
    classes = protocol['classes']; dm = read(HERE / 'inputs/manifest.json')
    daymanifest = read(HERE / 'inputs/evaluation_days_manifest.json')
    frozen_protocol = read(HERE / 'frozen_update/protocol.json')
    specs = {'march_late_validation': dict(source=HERE / dm['artifacts']['e2_validation']['path'], sha256=dm['artifacts']['e2_validation']['sha256'])}
    for r in daymanifest['artifacts']:
        month = Path(r['path']).stem.split('_')[1]
        specs[month] = dict(source=ROOT / r['source'], sha256=r['source_sha256'], day_source=HERE / 'inputs' / r['path'], day_sha256=r['sha256'])
    fits = []
    for p in sorted(checkpoint_dir.iterdir()):
        if p.is_dir() and (p / 'best.pt').exists() and (p / 'metrics.json').exists():
            m = read(p / 'metrics.json'); ident = m['identity']; job = ident['job']; support = Path(job['train_path']).stem
            if job['max_updates'] not in [3000, 10000]: raise ValueError('Unexpected E2 update budget')
            if not m['completed'] or m['completed_updates'] != job['max_updates']: raise ValueError('Incomplete fit')
            if ident['classes'] != classes or ident['train_file_sha256'] != frozen_protocol['support'][support]['sha256']:
                raise ValueError('E2/E4 support identity mismatch')
            if sha(HERE / job['train_path']) != ident['train_file_sha256']: raise ValueError('Training input changed')
            # Parent already verified archive and all artifact hashes; bind the selected file directly here.
            expected = m['artifact_sha256']['best.pt']
            if sha(p / 'best.pt') != expected: raise ValueError('Checkpoint hash mismatch')
            if sha(HERE / 'models.py') != ident['code_hashes']['models.py']:
                raise ValueError('Inference model source differs from the training source')
            fits.append((p, m, ident, support))
    if len(fits) != 6: raise ValueError(f'Expected6 fits,found{len(fits)}')
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), classes=classes, source_protocol_sha256=sha(checkpoint_dir / 'protocol_snapshot.json'),
                script_sha256=sha(Path(__file__)), model_source_sha256=sha(HERE / 'models.py'),
                checkpoints={p.name: sha(p / 'best.pt') for p, *_ in fits},
                sources={k: {kk: str(vv.relative_to(ROOT)) if isinstance(vv, Path) else vv for kk, vv in v.items()} for k, v in specs.items()},
                inference=dict(device='cpu', threads=2, interop_threads=1, nnpack=False, batch_size=512, dtype='float32'),
                metrics='Exact same row-normalized confusion F1 as frozen_update; fixed20classes/zero absent support.',
                bootstrap=dict(repetitions=args.bootstrap, random_seed=2026110502, unit='original local-day clusters', paired=True,
                               seed_models='401/402 fixed; average paired metric differences, no seed resampling', correction='none; exploratory conditional intervals'),
                environment=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__), platform=platform.platform()))
    pp = out / 'evaluation_plan.json'
    if pp.exists():
        old = read(pp)
        if {k: v for k, v in old.items() if k != 'created_utc'} != {k: v for k, v in plan.items() if k != 'created_utc'}: raise ValueError('Frozen evaluation plan changed')
    else:
        dump(pp, plan)
        (out / 'executed_evaluate_e2.py').write_bytes(Path(__file__).read_bytes())
    data = {}
    for pop, spec in specs.items():
        if sha(spec['source']) != spec['sha256']: raise ValueError('Query source changed')
        d = load(spec['source'])
        if 'day_source' in spec:
            if sha(spec['day_source']) != spec['day_sha256']: raise ValueError('Day mapping changed')
            days = load(spec['day_source'])
            if not np.array_equal(d['id'], days['id']): raise ValueError('Day ID order mismatch')
            d['day'] = days['day']
        data[pop] = d
    val = data['march_late_validation']; qi = np.concatenate([np.flatnonzero(val['y'] == c)[:5] for c in range(20)])
    if len(qi) != 100: raise ValueError('Benchmark query support incomplete')
    query = torch.tensor(val['X'][qi], dtype=torch.float32)
    records, parities, training, benches = [], [], [], []
    prediction_entries = defaultdict(list)
    for fit, m, ident, support in fits:
        model, state = get_model(fit / 'best.pt', classes)
        if state['meta'] != ident or state['updates'] != m['selected_updates']:
            raise ValueError('Selected checkpoint identity/update differs from the fit metadata')
        job = ident['job']; period = support.split('_')[1]; seed = int(job['seed'])
        pr, vs, vz = parity(model, fit, val, out / 'predictions'); parities.append(pr)
        print(json.dumps(dict(stage='parity', **{k: pr[k] for k in ['job', 'argmax_disagreements', 'max_abs_logit_difference']})), flush=True)
        b = benchmark(model, query); benches.append(dict(job=fit.name, period=period, seed=seed, **b))
        training.append(dict(job=fit.name, period=period, seed=seed, selected_updates=m['selected_updates'], completed_updates=m['completed_updates'],
                             train_uniform_f1=m['training']['uniform_macro_f1'], train_accuracy=m['training']['accuracy'], fit_seconds=m['elapsed_seconds']))
        for pop, d in data.items():
            dest = out / 'predictions' / fit.name / pop; mp = dest / 'metrics.json'; npz = dest / 'predictions.npz'
            identity = dict(job=fit.name, period=period, seed=seed, population=pop, method='student_ce', checkpoint_sha256=sha(fit / 'best.pt'),
                            source_sha256=specs[pop]['sha256'], support_source_sha256=ident['train_file_sha256'], evaluation_plan_sha256=sha(pp))
            start = time.perf_counter()
            if pop == 'march_late_validation': z = vz; score = vs
            elif mp.exists():
                old = read(mp)
                for k, v in identity.items():
                    if old[k] != v: raise ValueError('Cached identity mismatch')
                if sha(npz) != old['predictions_sha256']: raise ValueError('Cached prediction changed')
                a = load(npz); z = a['logits']; score = metrics(a['y'], z)
            else:
                z = infer(model, d['X']); score = metrics(d['y'], z)
            pred = z.argmax(1)
            if not npz.exists(): save_npz(npz, id=d['id'], y=d['y'], logits=z, predicted_label=pred.astype('u1'), day=d['day'])
            record = dict(**identity, **score, predictions_sha256=sha(npz), readout_seconds=time.perf_counter() - start,
                          all_logits_finite=bool(np.isfinite(z).all()))
            dump(mp, record); records.append(record)
            prediction_entries[pop].append(dict(method='student_ce', period=period, seed=seed, day=d['day'], id=d['id'], y=d['y'], pred=pred, score=score))
            print(json.dumps(dict(stage='readout', job=fit.name, population=pop, uniform_f1=score['uniform_macro_f1'])), flush=True)
            dump(out / 'status.json', dict(state='evaluating', completed=len(records), expected=24, last=identity))
        del model
    e4records = []
    for pop, d in data.items():
        for fit, m, ident, support in fits:
            for method in ['1nn', 'linear']:
                dest = HERE / 'frozen_update/predictions' / support / pop / method
                meta = read(dest / 'metrics.json'); a = load(dest / 'predictions.npz')
                if sha(dest / 'predictions.npz') != meta['predictions_sha256']: raise ValueError('E4 prediction hash changed')
                if meta['support_source_sha256'] != ident['train_file_sha256'] or not np.array_equal(a['id'], d['id']) or not np.array_equal(a['y'], d['y']):
                    raise ValueError('E4 pairing mismatch')
                score = metrics(a['y'], predicted=a['predicted_label'].astype('i8'))
                for k in METRICS:
                    if not np.isclose(score[k], meta[k], atol=1e-12): raise ValueError('E4 metric definition mismatch')
                e4records.append(dict(period=support.split('_')[1], method='public448_' + method, population=pop, seed=ident['job']['seed'], **score))
                prediction_entries[pop].append(dict(method='public448_' + method, period=support.split('_')[1], seed=ident['job']['seed'], day=d['day'], id=d['id'], y=d['y'], pred=a['predicted_label'].astype('i8'), score=score))
    paired = []
    for pop, entries in prediction_entries.items():
        paired += bootstrap_population(pop, entries, args.bootstrap, 2026110502)
    agg = aggregate(records); grouped = defaultdict(list)
    for r in e4records: grouped[r['period'], r['method'], r['population']].append(r)
    integrated = list(agg)
    for (period, method, pop), rr in grouped.items():
        r = dict(period=period, method=method, population=pop, seeds=[x['seed'] for x in rr], n=rr[0]['n'])
        for k in METRICS:
            vals = np.asarray([x[k] for x in rr]); r[k + '_mean'] = float(vals.mean()); r[k + '_sd'] = float(vals.std(ddof=1))
        integrated.append(r)
    summary = dict(state='completed', created_utc=datetime.now(timezone.utc).isoformat(), maximum_updates=fits[0][2]['job']['max_updates'],
                   evaluation_plan_sha256=sha(pp), checkpoint_dir=str(checkpoint_dir.relative_to(ROOT)), result_dir=str(out.relative_to(ROOT)),
                   monthly_evaluations=18, validation_parity_evaluations=6, all_logits_finite=True, records=records, aggregate_results=agg,
                   parity=parities, training=training, benchmarks=benches, integrated_aggregates=integrated, paired_day_bootstrap=paired,
                   limitations=['All query months historically observed; no new blind final test.', 'LateMarch validation selected checkpoints; fitting labels3847 plus55089validation and period-wide label curation.',
                                'Date bootstrap conditional on two fixed fitted seeds; no multiple-comparison adjustment or independent future-domain uncertainty.',
                                '3000 and10000updates have different from-initialization cosine schedules; neither is proof of optimization convergence.'])
    dump(out / 'summary.json', summary)
    csvsave(out / 'results.csv', [{k: r[k] for k in ['job', 'period', 'seed', 'population', 'n'] + METRICS + ['nll', 'predictions_sha256']} for r in records])
    csvsave(out / 'aggregate_results.csv', agg); csvsave(out / 'integrated_e4_results.csv', integrated)
    csvsave(out / 'paired_day_bootstrap.csv', paired); csvsave(out / 'cpu_benchmark.csv', benches)
    classrows = []
    for r in records:
        for i, service in enumerate(classes):
            classrows.append(dict(job=r['job'], period=r['period'], seed=r['seed'], population=r['population'], service=service, support=r['class_support'][i],
                                  precision=r['precision'][i], recall=r['recall'][i], natural_f1=r['per_class_f1'][i], uniform_f1=r['per_class_uniform_f1'][i]))
    csvsave(out / 'class_results.csv', classrows)
    make_report(summary, out, absolute(args.previous_summary) if args.previous_summary else None)
    dump(out / 'status.json', dict(state='completed', monthly_evaluations=18, validation_parity_evaluations=6, paired_bootstrap_rows=len(paired)))
    print(json.dumps(dict(stage='completed', output=str(out), monthly_evaluations=18, bootstrap_rows=len(paired))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-dir', '--checkpointdir', default='experiments/2026-11-05_autonomous_research/recovered_e2_round1/e2_results')
    parser.add_argument('--results-out', '--resultsout', default='experiments/2026-11-05_autonomous_research/e2_evaluation/round1')
    parser.add_argument('--previous-summary', default=None)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        output = absolute(args.results_out)
        make_report(read(output / 'summary.json'), output, absolute(args.previous_summary) if args.previous_summary else None)
        raise SystemExit(0)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    if torch._C._get_nnpack_enabled(): raise ValueError('NNPACK remains enabled')
    with threadpool_limits(limits=2): run(args)
