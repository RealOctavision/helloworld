"""Verify and summarize this local run only; previous results are read-only references."""
import sys
sys.dont_write_bytecode = True
import csv
import json
from pathlib import Path
import numpy as np
import torch
from run import HERE, SOURCE, SEEDS, VARIANTS, MONTHS, digest, dump, array_digest, metrics, ResourceGuard

LABELS = {'full': '전체 입력', 'no_ipt': 'IPT 제외', 'no_dir': 'DIR 제외', 'no_size': 'SIZE 제외'}


def write_csv(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    guard = ResourceGuard()
    guard.check(force=True)
    status = json.loads((HERE / 'status.json').read_text())
    assert status['state'] == 'completed'
    protocol = json.loads((HERE / 'protocol.json').read_text())
    assert digest(HERE / 'run.py') == protocol['runner_sha256']
    for name, expected in protocol['source_hashes'].items():
        assert digest(SOURCE / name) == expected
    artifacts = json.loads((HERE / 'artifacts.json').read_text())
    for name, expected in artifacts.items():
        assert digest(HERE / name) == expected, name
    rows, fits, records = [], [], {}
    for seed in SEEDS:
        guard.check(force=True)
        initial_hashes = set()
        for variant in VARIANTS:
            path = HERE / 'fits' / f'{variant}_s{seed}'
            fit = json.loads((path / 'metrics.json').read_text())
            checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
            assert fit['completed'] and fit['completed_updates'] == 1600
            assert fit['examples_seen'] == 200000 and fit['parameters'] == 20180
            assert fit['protocol_sha256'] == digest(HERE / 'protocol.json')
            assert (fit['seed'], fit['variant']) == (seed, variant)
            assert fit['best_sha256'] == digest(path / 'best.pt')
            assert checkpoint['meta']['seed'] == seed and checkpoint['meta']['variant'] == variant
            assert checkpoint['epoch'] == fit['selected_epoch']
            initial_hashes.add(fit['initial_state_sha256'])
            fits.append(dict(seed=seed, variant=variant, selected_epoch=fit['selected_epoch'],
                             training_f1=fit['training']['uniform_macro_f1'],
                             validation_f1=fit['validation']['macro_f1'],
                             elapsed_seconds=fit['elapsed_seconds'], paused_seconds=fit['paused_seconds']))
            for month in MONTHS:
                evaluation = HERE / 'evaluation' / month / f'{variant}_s{seed}'
                result = json.loads((evaluation / 'metrics.json').read_text())
                assert result['checkpoint_sha256'] == fit['best_sha256']
                with np.load(evaluation / 'predictions.npz', allow_pickle=False) as prediction:
                    assert array_digest(prediction['id']) == result['source_id_sha256']
                    assert array_digest(prediction['y']) == result['source_y_sha256']
                    actual = metrics(prediction['y'], prediction['pred'], 20)
                    assert actual == result['metrics']
                    if month == '202501':
                        with np.load(SOURCE / 'inputs' / f'google_only20_s{seed}.npz') as train:
                            assert not len(np.intersect1d(train['id'], prediction['id']))
                records[month, variant, seed] = result
                rows.append(dict(month=month, variant=variant, seed=seed, n=actual['n'],
                                 selected_epoch=fit['selected_epoch'],
                                 uniform_macro_f1=actual['uniform_macro_f1'], macro_f1=actual['macro_f1'],
                                 balanced_accuracy=actual['balanced_accuracy'], accuracy=actual['accuracy']))
        assert len(initial_hashes) == 1
    for month in MONTHS:
        assert len({records[month,v,s]['source_id_sha256'] for v in VARIANTS for s in SEEDS}) == 1
    summary, paired = [], []
    for month in MONTHS:
        baseline = np.array([records[month, 'full', s]['metrics']['uniform_macro_f1'] for s in SEEDS])
        for variant in VARIANTS:
            values = np.array([records[month, variant, s]['metrics']['uniform_macro_f1'] for s in SEEDS])
            summary.append(dict(month=month, variant=variant, seeds=5,
                                n=records[month, variant, 201]['metrics']['n'],
                                uniform_macro_f1_mean=float(values.mean()),
                                uniform_macro_f1_sd=float(values.std(ddof=1))))
            if variant != 'full':
                difference = 100*(values-baseline)
                paired.append(dict(month=month, variant=variant, reference='full', seeds=5,
                                   mean_delta_pp=float(difference.mean()), sd_delta_pp=float(difference.std(ddof=1)),
                                   minimum_delta_pp=float(difference.min()), maximum_delta_pp=float(difference.max()),
                                   wins=int((difference > 0).sum()), losses=int((difference < 0).sum())))
    write_csv('per_seed_metrics.csv', rows)
    write_csv('fit_summary.csv', fits)
    write_csv('monthly_summary.csv', summary)
    write_csv('paired_differences.csv', paired)
    previous = list(csv.DictReader((SOURCE / 'monthly_summary.csv').open(encoding='utf-8-sig')))
    previous = [r for r in previous if r['cohort']=='google_only20' and r['variant'] in ['baseline','no_size']]
    by_key = {(r['month'],r['variant']):r for r in summary}
    contrasts = {(r['month'],r['variant']):r for r in paired}
    old = {(r['month'],r['variant']):r for r in previous}
    ranking = sorted(list(VARIANTS)[1:], key=lambda v: np.mean([contrasts[m,v]['mean_delta_pp'] for m in MONTHS[1:]]))
    lines = ['# 로컬 채널 제거 재학습 실험', '',
             '**전체 입력·IPT 제외·DIR 제외·SIZE 제외를 각각 5seed로 재학습하고 평가했다.**', '',
             f'완료: 학습 20/20, 월별 평가 60/60. 추가 클라우드 사용 0 CU. '
             f'실행 {status["elapsed_seconds"]/60:.2f}분(다른 평가에 양보한 시간 {status["paused_seconds"]:.1f}초 포함).', '',
             '## 동일하게 맞춘 조건', '',
             '- 2026-11-02 student_followup의 Google 내부 20서비스, 1월 서비스당 200개, seed당 4,000개를 해시 확인 후 그대로 재사용.',
             '- seed 201~205의 저장된 초기 가중치와 seed별·epoch별 배치 순서를 모든 조건에서 공유.',
             '- 기존 baseline 1D CNN 20,180파라미터. CE 학습 50epoch, batch128, 1,600updates, AdamW(lr0.003, weight_decay0.0001), 5epoch warmup+cosine.',
             '- 2월 자연분포 Macro-F1 → 낮은 CE → 빠른 epoch 순으로 체크포인트 선택. 1·4·5월 평가로 다시 고르지 않음.',
             '- IPT=패킷 간 시간, DIR=전송 방향, SIZE=패킷 크기. 해당 채널을 학습·평가 모두에서 0으로 놓고 처음부터 재학습. 모델 구조·파라미터 수는 유지.',
             '- DIR을 제거해도 원래의 유효 패킷 마스크를 유지한다. 방향 부호 정보는 제거되지만 패킷 개수·패딩 위치는 남는다.',
             '- 이번 네 조건은 모두 로컬 MPS FP32. 이전 CUDA 학습과는 장치/라이브러리 수치 차이가 있으므로 장치가 같은 이번 전체 입력을 주 대조군으로 삼음.', '',
             '## 주 결과', '',
             '서비스균등가중 Macro-F1(%), 5seed 평균 ± 표본 표준편차. 일반 Macro-F1과 정확도는 원본 CSV에 별도 기록.', '',
             '| 조건 | 1월 | 4월 | 5월 |', '|---|---:|---:|---:|']
    for variant in VARIANTS:
        cells=[f'{100*by_key[m,variant]["uniform_macro_f1_mean"]:.2f} ± {100*by_key[m,variant]["uniform_macro_f1_sd"]:.2f}' for m in MONTHS]
        lines.append('| '+ ' | '.join([LABELS[variant]]+cells)+' |')
    lines += ['', '같은 seed의 전체 입력 대비 변화(pp). 음수는 채널을 빼고 성능이 하락했다는 뜻이다.', '',
              '| 제거 채널 | 1월 Δ | 4월 Δ | 5월 Δ | 4월/5월 하락 seed |', '|---|---:|---:|---:|---|']
    for variant in list(VARIANTS)[1:]:
        cells=[f'{contrasts[m,variant]["mean_delta_pp"]:+.2f}' for m in MONTHS]
        lines.append('| '+ ' | '.join([LABELS[variant]]+cells+[f'{contrasts["202504",variant]["losses"]}/5 · {contrasts["202505",variant]["losses"]}/5'])+' |')
    lines += ['', '## 해석', '',
              '4·5월 평균에서 제거 시 손실이 큰 순서는 **'+ ' → '.join(LABELS[v].replace(' 제외','') for v in ranking)+'**이다.',
              '이 결과는 해당 정보 없이 다시 학습했을 때 남은 채널로 얼마나 보완할 수 있는지를 보여준다. 채널 간 중복·상호작용이 있으므로 세 손실을 더해 전체 성능을 분해할 수는 없다.', '',
              '## 이전 CUDA 결과와 비교(참고)', '',
              '| 조건 | 월 | 이전 CUDA F1(%) | 이번 MPS F1(%) | 차이(pp) |', '|---|---|---:|---:|---:|']
    for variant,old_variant in [('full','baseline'),('no_size','no_size')]:
        for month in MONTHS:
            a=float(old[month,old_variant]['uniform_macro_f1_mean'])*100
            b=by_key[month,variant]['uniform_macro_f1_mean']*100
            lines.append(f'| {LABELS[variant]} | {month} | {a:.2f} | {b:.2f} | {b-a:+.2f} |')
    lines += ['', '## 검증과 한계', '',
              '- 입력 원본 SHA256, 초기 가중치, 체크포인트 실행 ID·epoch, 20회×1,600updates, 60개 예측의 행 ID·정답·혼동행렬을 확인했다. 1월 평가 행은 해당 학습 행과 겹치지 않는다.',
              '- 전체 입력과 SIZE 제거의 새 forward는 기존 구현과 CPU 출력이 정확히 일치했다. 제거한 값 변화에 대한 불변성과 DIR 제거 시 다른 채널의 gradient를 확인했다.',
              '- 5seed 표준편차는 신뢰구간이나 유의성 검정이 아니다. 이미 살펴본 4·5월의 탐색적 비교다.',
              '- 1월 200개/서비스 baseline CE에 대한 결론이다. 현재 Q1 교사·hybrid 학생·KD 모델에서 같은 효과라고 단정할 수 없다.',
              '- 기존 실험/원장/자동화는 수정하지 않았다. 본 채팅의 로컬 평가 프로세스가 관측되면 이 실행만 양보하도록 했다.', '',
              '## 원장과 파일', '']
    for filename,label in [('protocol.json','고정 설정·입력 해시'),('focused_checks.json','마스킹·구현 일치 확인'),
                           ('status.json','실제 완료·소요시간'),('per_seed_metrics.csv','seed별 원본 수치'),
                           ('monthly_summary.csv','월별 평균·표준편차'),('paired_differences.csv','같은 seed 비교'),
                           ('fit_summary.csv','학습·검증·선택 epoch'),('artifacts.json','체크포인트·예측 파일 SHA256')]:
        lines.append(f'- [{label}]({HERE / filename})')
    lines.append(f'- [이전 CUDA 실험 보고서]({ROOT_REPORT()})')
    (HERE / 'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE / 'verification.json',dict(passed=True,completed_fits=20,monthly_evaluations=60,
                                      artifacts_checked=len(artifacts),same_initial_state_per_seed=True,
                                      same_eval_ids_all_conditions=True,january_train_eval_disjoint=True,
                                      predictions_recomputed=True,report_sha256=digest(HERE/'report.md')))
    print(json.dumps(dict(summary=summary,paired=paired,status=status),ensure_ascii=False,indent=2))


def ROOT_REPORT():
    return HERE.parents[1] / 'reports/2026-11-02_student_followup/report.md'


if __name__ == '__main__':
    main()
