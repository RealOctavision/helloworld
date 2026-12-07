"""Present measured comparisons; all source results must exist first."""
import csv
from pathlib import Path
import numpy as np
from baselines import HERE, SOURCE, read


def load(name):
    with (HERE/'results'/name).open() as f:return list(csv.DictReader(f))


def main():
    rows=load('comparison.csv');effects=load('paired_effects.csv');decisions=load('decision_rules.csv')
    services=load('services.csv');latency=read(HERE/'latency.json');verification=read(HERE/'results/verification.json')
    names={'lightgbm':'LightGBM','frozen_linear':'고정 공개 CNN + 선형층','cnn_mlp':'우리 CNN + MLP'}
    armnames={'no_ipt':'시간 제외','with_ipt':'시간 포함'}
    lookup={(r['kind'],r['arm']):r for r in rows}
    table=['# 동일 조건 LightGBM·고정 임베딩·CNN 비교', '',
        '2026-11-15 · 실제 학습과 전체 시험을 완료했다. 비교 대상 CNN은 앞서 보고한 **3만cap·48k update 단일 CNN+MLP**다. 별도 target90/전체흐름 실험 모델을 섞지 않았다.', '',
        '**공통:** M 학습 1,307,507행, XS 시험912,170행, 50서비스+3배경, 첫30 PPI, 자연 빈도 일반 Macro-F1. 시간 제외/포함을 나눴다. 같은 학습 ID·공개 초기화(신경망)·calibration/selection·시험행을 사용했다. 기존 시험을 이용한 후향 비교이고 외부/미래 블라인드 평가가 아니다.', '',
        '## 분류 성능', '', '| 모델 | 시간 제외 F1 | 시간 포함 F1 | 시간 제외 accuracy | 시간 포함 accuracy |', '|---|---:|---:|---:|---:|']
    for kind in names:
        table.append(f"| {names[kind]} | {float(lookup[kind,'no_ipt']['macro_f1_pct']):.2f}% | {float(lookup[kind,'with_ipt']['macro_f1_pct']):.2f}% | {float(lookup[kind,'no_ipt']['accuracy_pct']):.2f}% | {float(lookup[kind,'with_ipt']['accuracy_pct']):.2f}% |")
    table += ['', '![분류 성능과 동일 CPU의 묶음 처리량](results/comparison.png)', '', '모든 점수는 각 모델에 같은 종류의 판정 보정을 허용하고 개발 데이터에서 선택한 뒤 고정한 시스템의 점수다. 고정 표현 대비 차이는 백본 미세조정·BN 적응·MLP를 함께 바꾼 효과이므로 MLP 단독 기여로 해석하지 않는다. 클래스별 우세 수는 이 시험 표본의 관측값이며, 특히 표본이 적은 서비스의 일반화 우위를 보장하지 않는다.', '',
              '| 우리 CNN − 비교군 | 시간 | ΔF1 (%p) | 일자 대응95%구간 (%p) | 클래스 F1 우세 수 |','|---|---|---:|---|---:|']
    for e in effects:
        r=next(r for r in rows if r['model']==e['baseline'])
        ref={s['service']:float(s['f1_pct']) for s in services if s['model']==e['reference']}
        wins=sum(ref[s['service']]>float(s['f1_pct']) for s in services if s['model']==e['baseline'])
        table.append(f"| {names[r['kind']]} | {armnames[r['arm']]} | {float(e['cnn_minus_baseline_pp']):+.2f} | [{float(e['day_ci_low_pp']):+.2f}, {float(e['day_ci_high_pp']):+.2f}] | {wins}/53 |")
    table += ['', f"같은 {verification['bootstrap_days']}개 일자를 모델 간 대응하여1,000회 재표집했다. 단일 학습시드815의 시험 표집 변동이며 학습시드 변동이나 새환경 성능을 포함하지 않는다.", '',
              '## 같은 CPU에서 다시 측정한 처리속도', '',
              f"장치: {latency['cpu']}, {latency['platform']}, CPU2-thread. 각 조건 warmup10회 후100회, 같은 자연 빈도 selection 표본을 모델마다 전달하고 실행 순서를 회전했다.", '',
              '| 모델 | 입력 | batch1 p50 / p95(ms) | batch256 처리량(flows/s) | 모델 파일(MB) |',
              '|---|---|---:|---:|---:|']
    for r in rows:
        table.append(f"| {names[r['kind']]} | {armnames[r['arm']]} | {float(r['cpu_batch1_p50_ms']):.3f} / {float(r['cpu_batch1_p95_ms']):.3f} | {float(r['cpu_batch256_flows_s']):,.0f} | {float(r['checkpoint_MB']):.2f} |")
    table += ['', '**고정 임베딩 모델도 encoder 전체 실행 비용을 포함**했다. 미리 저장한 임베딩의 선형층 계산만 재지 않았다. 입력 canonicalization·특징 추출/encoder·모델·고정 판정 보정을 포함하고, 캡처·30패킷 관측 대기·PCAP 파싱·디스크·모델 로딩·큐 대기는 제외했다. 처리량은batch256 p50에서 계산하며 단일 연결 지연과 다르다. 일반 데스크톱의 다른 작업 부하는 완전히 통제하지 못했으므로 같은 순서회전 측정 안에서 해석한다.', '',
              '## 학습 예산을 맞춘 범위와 한계', '',
              '| 모델 | 입력 | 완료 update/round | 선택 checkpoint | 학습 단계 실측(s) | 임베딩 추출(s, 포함) |',
              '|---|---|---:|---:|---:|---:|']
    for r in rows:
        table.append(f"| {names[r['kind']]} | {armnames[r['arm']]} | {r['completed_updates_or_rounds']} | {r['selected_step']} | {float(r['training_stage_s']):.1f} | {float(r['embedding_stage_s']):.1f} |")
    table += ['', '같은 데이터와 학습 예산은 이번 과제의 downstream 학습을 뜻한다. 두 신경망은 같은 공개 사전학습을 사용하고 LightGBM은 이 과제 데이터에서 새로 학습했다. 공개 사전학습에 사용된 데이터와 계산 비용은 이번 예산에 포함되지 않는다. 따라서 LightGBM 대비 차이는 사전학습을 포함한 시스템 비교이며, 고정 표현 대비 차이는 같은 사전학습 이후의 적응 효과를 비교한다.', '',
              '선형층은48,000 update·배치128·클래스균등 표집·시드·표본 순서를 CNN과 정확히 맞췄다. 공개 encoder의 가중치와 BN 버퍼는 불변이다. 선형층 LR1e-3은 full-CNN LR5e-4와 다르며, 동결표현에 맞춘 한 개의 고정 설정이다. 표현은 같은 backbone의448차원이며 공개 논문의 압축256차원 최근접 모델 전체를 재현한 것은 아니다.', '',
              'LightGBM은 같은130만행과 클래스균등 목적에 대응하는 가중치를 쓰고, 최대400 round 또는 기존 CNN 학습단계의1546/1642초 상한을 적용했다. 1 round는53개 트리다. CPU 트리 round와 MPS 신경망 update의 FLOPs·노출횟수는 같다고 할 수 없다. 벽시계 예산에는 다른 로컬 작업과 동시 후처리의 영향을 받을 수 있다. 완료한 한 round와 경계 checkpoint 채점 때문에 발생한 초과는 아래에 공개한다. 따라서 결과는 **같은 라벨 데이터와 명시된 제한 예산의 비교**이며 최적 튜닝된 LightGBM 계열 전체보다 우수하다는 결론은 아니다.', '',
              '| LightGBM | 시간 상한(s) | 실제 종료(s) | 경계 완료 초과(s) | 검증 이력 |', '|---|---:|---:|---:|---|']
    for arm in armnames:
        run=HERE/'runs'/f'lightgbm_{arm}_s815';complete=read(run/'complete.json');history=read(run/'history.json')
        curve=' → '.join(f"{h['step']}round:{100*h['selection_f1']:.2f}%" for h in history)
        table.append(f"| {armnames[arm]} | {complete['ceiling_seconds']:.1f} | {complete['elapsed_seconds']:.1f} | {complete['budget_overrun_seconds']:.1f} | {curve} |")
    table += ['', '학습 시간 표는 기존CNN 학습 당시와 이번 실행의 기록이다. 이번 CPU 추론 속도 표와 달리 모든 학습을 같은 시간대·동일 장치에서 다시 돌린 표가 아니다. 전체 calibration·최종test 채점 시간은 학습 단계와 분리했다. 시간 제외 트리의 학습 후 채점은 두 번째 트리 학습과 CPU 경합을 줄이기 위해 잠시 보류했다(`execution_notes.json`). 따라서 그 calibration 벽시계 기록에는 보류 시간이 포함된다. cap3만은 gradient 학습행 상한이며 prior·calibration·selection 라벨이 추가되므로 few-shot 라벨 예산이라고 하지 않는다.', '',
              '## 보정 전후: 같은 가중치에서의 차이', '',
              '| 모델 | 입력 | raw F1 | 공통 prior F1 | 선택 보정 F1 |','|---|---|---:|---:|---:|']
    for r in rows:
        dec={v['decision']:float(v['macro_f1_pct']) for v in decisions if v['model']==r['model']}
        table.append(f"| {names[r['kind']]} | {armnames[r['arm']]} | {dec['raw']:.2f} | {dec['common_prior']:.2f} | {dec['selected']:.2f} |")
    table += ['', 'raw는 logits의 argmax다. 공통 prior는 각 클래스의 logit에 `log(p_train) - log(1/53)`을 계수 1로 더한 것이다. 선택 보정은 같은 prior grid·클래스별 coordinate fitting·길이 조건 보정/축소 후보에서 calibration으로 학습하고 selection으로 고른다. test로 보정값을 맞추지 않았다.', '',
              '## 서비스별로 남는 문제', '',
              '| 우리 CNN의 낮은 서비스 | 입력 | support | F1 | LightGBM F1 | 고정표현 F1 |','|---|---|---:|---:|---:|---:|']
    for arm in armnames:
        cnn=sorted([r for r in services if r['model']==f'cnn_mlp_{arm}'],key=lambda r:float(r['f1_pct']))[:5]
        for r in cnn:
            others={kind:next(s for s in services if s['model']==f'{kind}_{arm}_s815' and s['service']==r['service']) for kind in ['lightgbm','frozen_linear']}
            table.append(f"| {r['service']} | {armnames[arm]} | {r['support']} | {float(r['f1_pct']):.2f} | {float(others['lightgbm']['f1_pct']):.2f} | {float(others['frozen_linear']['f1_pct']):.2f} |")
    table += ['', '비교군보다 높은 점수와 충분한 절대 성능은 구분해야 한다. usercentrics·google-imasdk·google-drive 등에는 여전히 오류가 많이 남는다. 전체 서비스별 P/R/F1은 `results/services.csv`에 있고, 위 5개는 사후 실패 진단이다.', '',
              '## 재현과 검증', '',
              '- 학습행 해시·동일 ordered 시험ID·라벨·모델/보정 freeze를 확인했다.',
              '- 두 선형층의48k 표본순서 hash는 기준CNN과 같고, encoder 가중치·BN 버퍼는 학습 전후 동일했다.',
              '- 저장한 실제 예측으로6개모델의 Macro-F1을 재계산했다.',
              '- CPU 추론경로는각모델2048개 시험표본을 저장 예측과 대조했다. 장치 차이에 따른 불일치도 아래에 그대로 기록한다.', '',
              '| 모델 | 확인 표본 | 저장 예측과 CPU 불일치 |','|---|---:|---:|']
    for r in latency['prediction_check']:table.append(f"| {r['model']} | {r['rows']} | {r['prediction_disagreements']} |")
    table += ['', '[실행 규약](PROTOCOL.md) · [분류/속도 CSV](results/comparison.csv) · [대응 차이](results/paired_effects.csv) · [판정 규칙별 CSV](results/decision_rules.csv) · [원시 timing](latency.json) · [검증 기록](results/verification.json) · [비교군 선정의 선행연구 근거](../2026-11-15_evaluation_benchmark/BENCHMARK_KO.md)', '',
              '학습·보정·시험 코드는 `baselines.py`, 같은CPU timing은 `benchmark_latency.py`, 예측 재집계와 신뢰구간은 `compare.py`다. 각 run의 `source/`에 실행 당시 코드를 보존했다. LightGBM 실행 시 이 환경의 libomp 경로는 설치된 torch/lib를 DYLD_FALLBACK_LIBRARY_PATH로 지정했다. 원본 CNN 실험 파일은 변경하지 않았다.']
    (HERE/'RESULTS_KO.md').write_text('\n'.join(table)+'\n')
    plot(rows,lookup,names)


def plot(rows,lookup,names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    kinds=list(names);labels=['LightGBM','Frozen CNN\n+ Linear','Fine-tuned CNN\n+ MLP']
    for arm,offset,color in [('no_ipt',-.18,'#087f8c'),('with_ipt',.18,'#ce5a31')]:
        xx=np.arange(3)+offset
        scores=[float(lookup[k,arm]['macro_f1_pct']) for k in kinds]
        speeds=[float(lookup[k,arm]['cpu_batch256_flows_s'])/1000 for k in kinds]
        axes[0].bar(xx,scores,.34,color=color,label=arm)
        axes[1].bar(xx,speeds,.34,color=color,label=arm)
        for x,y in zip(xx,scores):axes[0].text(x,y+1,f'{y:.2f}',ha='center',fontsize=9)
        for x,y in zip(xx,speeds):axes[1].text(x,y+max(speeds)*.025,f'{y:.2f}',ha='center',fontsize=9)
    axes[0].set(ylabel='Natural macro-F1 (%)',ylim=(0,100),title='Identical 912,170 test flows')
    axes[1].set(ylabel='Thousand flows/s (batch256)',title='Same CPU, two threads; encoder included')
    axes[1].set_ylim(0,max(float(r['cpu_batch256_flows_s'])/1000 for r in rows)*1.2)
    for ax in axes:
        ax.set_xticks(range(3),labels);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    axes[0].legend(loc='lower right');fig.suptitle('QUIC53 matched baselines | One training seed | Stated training budgets')
    fig.savefig(HERE/'results/comparison.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
