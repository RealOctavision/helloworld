"""Rebuild a descriptive benchmark from frozen local results; no fitting/inference.

Python standard library only. --plot additionally uses installed matplotlib.
Input confusion matrices use true classes on rows and predicted classes on columns.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / '2026-11-15_overnight53_local'


def metrics(cm):
    c = len(cm)
    if not c or any(len(row) != c for row in cm):
        raise ValueError('Expected a nonempty square confusion matrix')
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for row in cm for v in row):
        raise ValueError('Expected nonnegative integer counts')
    support = [sum(row) for row in cm]
    total = sum(support)
    if not total:
        raise ValueError('Empty evaluation is not a zero-score result')
    predicted = [sum(row[j] for row in cm) for j in range(c)]
    tp = [cm[j][j] for j in range(c)]
    div = lambda a, b: a / b if b else 0.0
    f1 = [div(2 * tp[j], support[j] + predicted[j]) for j in range(c)]
    return dict(rows=total, macro_f1_pct=100 * sum(f1) / c,
                accuracy_pct=100 * sum(tp) / total,
                precision=[div(tp[j], predicted[j]) for j in range(c)],
                recall=[div(tp[j], support[j]) for j in range(c)], f1=f1,
                support=support, fp=[predicted[j] - tp[j] for j in range(c)])


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    ap.add_argument('--output', type=Path, default=HERE / 'results')
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Write the scorecard outside the source campaign')
    output.mkdir(parents=True, exist_ok=True)
    sources = {}

    def read(rel, is_csv=False):
        path = source / rel
        raw = path.read_bytes()
        sources[rel] = hashlib.sha256(raw).hexdigest()
        text = raw.decode('utf-8')
        return list(csv.DictReader(text.splitlines())) if is_csv else json.loads(text)

    manifest = read('data/manifest.json')
    freeze = read('frozen_selection.json')
    frozen = {r['run']: r for r in freeze['candidates']}
    classes = manifest['classes']
    if len(classes) != 53 or len(set(classes)) != 53:
        raise ValueError('This benchmark version requires the fixed 53-class map')
    named = [i for i, name in enumerate(classes) if not name.endswith('-background')]
    google = [i for i, name in enumerate(classes) if name.startswith('google-') or name in
              {'youtube', 'firebase-crashlytics', 'chrome-remotedesktop'}]
    # Fixed from development-side natural frequencies, never test difficulty.
    tail = sorted(named, key=lambda i: (manifest['counts']['train']['support'][i], classes[i]))[:13]
    all_models = read('final_results/all_test_models.csv', True)
    uncertainty = {r['run']: r for r in read('final_uncertainty.json')['rows']}
    profiles = read('profile_cpu.json')
    profile_by_run = {(r['run'], r['batch_size']): r for r in profiles['rows']}
    paired = read('controls_google/paired_effects.json')
    results, service_rows, monthly_rows, matched_protocols = [], [], [], []
    for row in all_models:
        run = row['run']
        if row['cap'] != '30000' and row['architecture'] != 'ensemble':
            continue
        saved = read(f'full_test/{run}/metrics.json')
        ev = read(f'full_test/{run}/evaluation.json')
        for key in ('checkpoint_sha256', 'bias_sha256', 'data_manifest_sha256'):
            if ev[key] != frozen[run][key]:
                raise ValueError(f'{run}: frozen {key} mismatch')
        if ev['split'] != 'test' or ev['data_manifest_sha256'] != sources['data/manifest.json']:
            raise ValueError(f'{run}: incompatible evaluation split/manifest')
        m = metrics(saved['overall']['confusion'])
        if len(saved['overall']['confusion']) != len(classes):
            raise ValueError(f'{run}: class count mismatch')
        if m['support'] != manifest['counts']['test']['support']:
            raise ValueError(f'{run}: test cohort support mismatch')
        if abs(m['macro_f1_pct'] - float(row['test_macro_f1_pct'])) > 1e-8:
            raise ValueError(f'{run}: score mismatch')
        is_ensemble = row['architecture'] == 'ensemble'
        label = 'CNN + Graph' if is_ensemble else (
            'Public CNN + MLP' if '_mlp_' in run else
            'Scratch CNN + Linear' if run.startswith('scratch') else 'Public CNN + Linear')
        if not is_ensemble:
            protocol = read(f'runs/{run}/protocol.json')
            fields = ('train_indices_sha256', 'train_rows', 'steps', 'batch', 'seed',
                      'lr', 'device', 'sample_prior', 'batchnorm', 'learning_rate')
            matched_protocols.append({k: protocol[k] for k in fields})
            if int(row['selected_step']) != 48000:
                raise ValueError('Matched comparison requires checkpoint step 48000')
        mean = lambda indexes: 100 * sum(m['f1'][i] for i in indexes) / len(indexes)
        u = uncertainty.get(run, {})
        p1, p256 = profile_by_run.get((run, 1), {}), profile_by_run.get((run, 256), {})
        monthly = []
        for month, data in sorted(saved['by_month'].items()):
            mm = metrics(data['confusion'])
            monthly.append(mm['macro_f1_pct'])
            monthly_rows.append(dict(run=run, model=label, arm=row['arm'], month=month,
                                     rows=mm['rows'], macro_f1_53_pct=mm['macro_f1_pct'],
                                     interpretation='mixed-month subgroup, not future test'))
        results.append(dict(run=run, model=label, arm=row['arm'],
            comparison_group='extra_compute_ensemble' if is_ensemble else 'matched_30k_48k',
            rows=m['rows'], macro_f1_53_pct=m['macro_f1_pct'], accuracy_pct=m['accuracy_pct'],
            service50_macro_f1_pct=mean(named), google25_macro_f1_pct=mean(google),
            tail13_macro_f1_pct=mean(tail), worst10_mean_f1_pct=100 * sum(sorted(m['f1'])[:10]) / 10,
            classes_f1_at_least80=sum(v >= .8 for v in m['f1']),
            worst_month_f1_pct=min(monthly), parameters=int(row['parameters']),
            day_ci_low_pct=u.get('day_ci95_pct', ['', ''])[0],
            day_ci_high_pct=u.get('day_ci95_pct', ['', ''])[1],
            cpu_batch1_p50_ms=p1.get('end_to_end_p50_ms', ''),
            cpu_batch1_p95_ms=p1.get('end_to_end_p95_ms', ''),
            cpu_batch256_p50_ms=p256.get('end_to_end_p50_ms', ''),
            cpu_batch256_flows_per_s=p256.get('flows_per_second', ''),
            checkpoint_bytes=p1.get('checkpoint_bytes', ''),
            evidence='existing frozen same-corpus test; one training seed'))
        for i, name in enumerate(classes):
            service_rows.append(dict(run=run, model=label, arm=row['arm'], service=name,
                support=m['support'][i], precision_pct=100*m['precision'][i],
                recall_pct=100*m['recall'][i], f1_pct=100*m['f1'][i],
                false_positives=m['fp'][i], fp_per_10000_all_flows=10000*m['fp'][i]/m['rows'],
                fpr_pct=100*m['fp'][i]/(m['rows']-m['support'][i]),
                is_tail13=i in tail, is_google25=i in google))
    if len(matched_protocols) != 6 or any(p != matched_protocols[0] for p in matched_protocols):
        raise ValueError('Six CNN conditions do not share the required training contract')
    by_run = {r['run']: r for r in results}
    effect_rows = []
    for r in paired['rows']:
        diff = by_run[r['after']]['macro_f1_53_pct'] - by_run[r['before']]['macro_f1_53_pct']
        if not math.isclose(diff, r['delta_pp'], abs_tol=1e-8):
            raise ValueError('Paired effect does not match recomputed scores')
        effect_rows.append(dict(effect=r['effect'], arm=r['arm'], before=r['before'], after=r['after'],
            delta_pp=diff, day_ci_low_pp=r['paired_day_ci95_pp'][0],
            day_ci_high_pp=r['paired_day_ci95_pp'][1],
            interpretation='existing paired-day bootstrap, one training seed, descriptive'))
    write_csv(output/'scorecard.csv', results)
    write_csv(output/'services.csv', service_rows)
    write_csv(output/'months.csv', monthly_rows)
    write_csv(output/'paired_effects.csv', effect_rows)
    metadata = dict(version='quic53-benchmark-v1', status='retrospective_scorecard',
        source=str(source), sources_sha256=sources,
        build_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        tail13_basis='Lowest 13 of 50 named services by XS natural train support; ties by name',
        tail13=[classes[i] for i in tail], google25=[classes[i] for i in google],
        subset_metric='Average class F1 from complete 53-class confusion; no true-label filtering',
        worst10='Post-hoc diagnostic; class membership can differ across models',
        latency_scope=profiles['scope'], latency_original_repeats=profiles['repeats'],
        latency_original_platform=profiles['platform'],
        validation=dict(confusion_reaggregations=len(results), frozen_records_matched=True,
            identical_six_cnn_training_contract=True, existing_scores_matched=True),
        new_training=False, new_model_inference=False, new_external_evaluation=False)
    (output/'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 현재 모델의 평가표', '',
        '2026-11-15 기존 고정 시험 재집계. 912,170흐름, 53범주, 자연 빈도, 단일 학습시드.', '',
        '| 모델 | 시간 | F1 | 50서비스 F1 | Google25 F1 | 하위 빈도13 F1 | F1≥80 클래스 | 최저 월 F1 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['model']} | {r['arm']} | {r['macro_f1_53_pct']:.2f} | "
            f"{r['service50_macro_f1_pct']:.2f} | {r['google25_macro_f1_pct']:.2f} | "
            f"{r['tail13_macro_f1_pct']:.2f} | {r['classes_f1_at_least80']}/53 | {r['worst_month_f1_pct']:.2f} |")
    lines += ['', '50서비스·Google·하위빈도는 전체 혼동행렬에서 해당 클래스 F1을 평균했다. '
        '다른 클래스에서 유입된 오탐을 유지한다. 최저 월은 혼합월 시험의 부분집합이며 미래 성능이 아니다.', '',
        '| 변경 | 시간 | ΔF1 (%p) | 일자 대응 95%구간 (%p) |', '|---|---|---:|---|']
    for r in effect_rows:
        lines.append(f"| {r['effect']} | {r['arm']} | {r['delta_pp']:+.3f} | "
                     f"[{r['day_ci_low_pp']:+.3f}, {r['day_ci_high_pp']:+.3f}] |")
    lines += ['', '구간은 기존 1,000회 일자 bootstrap을 재사용했다. 학습시드 간 변동은 포함하지 않는다.', '',
        '| 모델 | 시간 | CPU batch1 p50/p95(ms) | CPU batch256 처리량(flows/s) | 파라미터 |',
        '|---|---|---:|---:|---:|']
    for r in results:
        if r['cpu_batch1_p50_ms'] != '':
            lines.append(f"| {r['model']} | {r['arm']} | {r['cpu_batch1_p50_ms']:.3f} / "
                f"{r['cpu_batch1_p95_ms']:.3f} | {r['cpu_batch256_flows_per_s']:.0f} | {r['parameters']:,} |")
    lines += ['', '기존 CPU 2-thread·warmup5·30반복 측정 재사용. 전처리·추론·판정 보정 포함, '
        '패킷 관측 대기·캡처·파싱 제외. batch256 처리량을 단일흐름 지연으로 해석하지 않는다.', '',
        '모든 원본 경로·해시와 집계 정의는 `provenance.json`, 서비스별 오탐은 `services.csv`에 있다.']
    (output/'SCORECARD_KO.md').write_text('\n'.join(lines)+'\n')
    if args.plot:
        plot(results, effect_rows, output)
    print(json.dumps(dict(output=str(output), models=len(results), service_rows=len(service_rows),
                          matched_effects=len(effect_rows), new_training=False), ensure_ascii=False))


def plot(rows, effects, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    colors = {'no_ipt':'#087f8c', 'with_ipt':'#ce5a31'}
    labels = ['Scratch CNN + Linear', 'Public CNN + Linear', 'Public CNN + MLP']
    for arm, offset in [('no_ipt', -.12), ('with_ipt', .12)]:
        selected = [next(r for r in rows if r['model']==name and r['arm']==arm) for name in labels]
        xs = [r['macro_f1_53_pct'] for r in selected]
        ys = [i+offset for i in range(3)]
        axes[0].scatter(xs, ys, color=colors[arm], label=arm, s=65)
        for x,y in zip(xs,ys):
            axes[0].annotate(f'{x:.2f}', (x,y), xytext=(7,0), textcoords='offset points', va='center', fontsize=9)
    axes[0].set(yticks=range(3), yticklabels=labels, xlim=(83,86.8), ylim=(2.6,-.7),
                xlabel='Natural macro-F1 (%)', title='Same data and training budget')
    axes[0].legend(loc='lower right', fontsize=9)
    for i,r in enumerate(effects):
        x=r['delta_pp']; lo=r['day_ci_low_pp']; hi=r['day_ci_high_pp']
        axes[1].errorbar(x, i, xerr=[[x-lo],[hi-x]], fmt='o', capsize=4, color=colors[r['arm']])
    axes[1].set(yticks=range(4), yticklabels=[f"{r['effect'].replace('_',' ')}\n{r['arm']}" for r in effects],
                xlabel='Macro-F1 difference (percentage points)', title='Paired day bootstrap: 95% intervals',
                xlim=(-.1,1.45), ylim=(3.7,-.7))
    axes[1].axvline(0,color='#777',linewidth=1,linestyle='--')
    for ax in axes:
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('QUIC53 benchmark v1 | 912,170 flows | one training seed', fontsize=14)
    fig.savefig(output/'matched_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
