"""Render the fixed operating-condition appendix from row-aligned score tables."""
import csv
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
def read(f):
    with (HERE/f).open() as stream: return list(csv.DictReader(stream))

per=read("per_seed.csv")
kpi=read("operational_kpi.csv")
cost=read("cpu_latency.csv")
cohorts=read("cohorts.csv")
arms=("M2","B_oldKD","P_publicOldKD","D_KD")
labels={"M2":"중간발표 교사 M2","B_oldKD":"구간 CNN 학생 B_oldKD","P_publicOldKD":"공개 1블록 학생 P_publicOldKD","D_KD":"저랭크 4블록 학생 D_KD"}
assert len(per)==40 and len(kpi)==30 and len(cost)==20 and len(cohorts)==2
def avg(rows,k): return mean(float(row[k]) for row in rows)
def signed(value): return ("+" if value>0 else "")+f"{value:.2f}"

report=["# 관측 1초 제한에서 동결한 교사·학생을 다시 채점한 결과",
"", "학교 혼합20의 원래 규약은 시간 제한 없이 첫 최대 30개 패킷을 쓰는 방식이다. 초기 9월 계획은 30번째 패킷과 첫 패킷 후 1,000ms 중 먼저 도달하는 시점에서 관측을 끝낸다. 같은 4월·5월 시험 행에서 후자의 방식으로 입력만 잘라 교사와 학생이 어떤 성능을 내는지 확인했다. 학교 원 성적은 원래 규약에 보존하고 여기서는 1초 관측 정책에서의 손익을 따로 판정한다. 저랭크 학생은 일반 Macro-F1이 4월 52.31, 5월 52.17이었고 같은 1초를 본 교사보다 평균 1.20·1.26%p 낮았다. 실제 파라미터 수가 5배 이상 작고 교사와 2%p 이내라는 두 기준을 4월 3/5시드, 5월 4/5시드에서 함께 충족했다.",
"", "## 몇 건의 입력이 달라졌나", "",
"| 월 | 전체 행 | 패킷이 줄어든 행 | 정확히 1,000ms에 도착한 패킷이 있는 행 | 시한 내 30개 도착 | 30개가 안 차 타이머 종료 | 모의 관측 종료 p50 / p95 |",
"|---|---:|---:|---:|---:|---:|---:|"]
for r in cohorts:
    report.append(f"| {r['month']} | {int(r['n']):,} | {int(r['cropped_rows']):,} ({float(r['cropped_pct']):.2f}%) | {int(r['exactly_1000ms_packet_rows']):,} | {int(r['thirty_available_by_deadline']):,} | {int(r['timer_required_rows']):,} ({float(r['timer_required_pct']):.2f}%) | {float(r['modeled_stop_p50_ms']):,.0f} / {float(r['modeled_stop_p95_ms']):,.0f} ms |")
report.extend(["", "첫 패킷을 0ms로 두었다. 저장된 정수 밀리초 IPT를 순서대로 더해 1,000ms 이하로 도착한 가장 긴 접두를 남기고 나머지 IPT·방향·크기를 전부 0으로 패딩했다. 30개가 일찍 도착하면 즉시 관측을 종료한다. 짧은 흐름에는 앞당긴 종료 신호를 가정하지 않고 1초 타이머를 적용했다. 따라서 일찍 끝난 것처럼 보이는 짧은 기록에서도 마지막 저장 패킷의 도착시각을 관측 종료 시각으로 쓰지 않는다. 30번째 패킷이 정확히 1,000ms에 도착하면 ‘시한 내 30개 도착’에 포함했다.",
"", "모든 원본이 int32 [N,3,30]이고 방향 0의 모든 위치가 뒤쪽에 연속되며 세 채널 모두 0임을 확인했다. 각 흐름의 첫 IPT가 0이고 모든 IPT가 0 이상이다. 정확히 1,000ms 포함 및 1,001ms 제외를 검사했고 4월·5월 모든 744,452건의 변환 결과가 9월 초기 계획의 독립 구현과 원소 단위로 일치했다. 두 월에서 65,000ms IPT 클립 상한에 닿은 원소는 0개였다. 원자료 시각이 밀리초로 양자화돼 실제 패킷 도착 경계와 일치하는지는 이 재생으로 확인할 수 없다. [전체 입력 대조](input_verification.json) · [관측 통계](cohorts.csv)",
"", "## 같은 모델에서 30패킷 대비 무엇이 달라졌나", "", "일반 Macro-F1은 원래 행 빈도를 사용해 서비스별 F1을 구한 뒤 20개 서비스에 똑같은 비중을 주어 평균한 값이다. 모든 수치는 모델을 바꾸지 않고 5시드 각각을 계산한 뒤 낸 평균이다. 손실은 「원래 F1 − 1초 F1」로, 양수일수록 1초에서 성능이 떨어진다.", "",
"| 월 | 동결 모델 | 원래 일반 F1 | 1초 일반 F1 | 손실 (%p) | 시드별 F1 손실 범위 (%p) | 원래 정확도 | 1초 정확도 | 정확도 손실 (%p) |",
"|---|---|---:|---:|---:|---:|---:|---:|---:|"])
for month in ("202504","202505"):
    for arm in arms:
        g=[r for r in per if r["month"]==month and r["arm"]==arm]
        losses=[float(r["loss_natural_f1_pp"]) for r in g]
        report.append(f"| {month} | {labels[arm]} | {avg(g,'full_natural_f1'):.2f} | {avg(g,'timeout_natural_f1'):.2f} | {signed(mean(losses))} | {signed(min(losses))} ~ {signed(max(losses))} | {avg(g,'full_accuracy'):.2f} | {avg(g,'timeout_accuracy'):.2f} | {signed(avg(g,'loss_accuracy_pp'))} |")
report.extend(["", "시드 201~205의 순서와 일반·서비스균등 F1, 정확도의 원점수·차이, 예측이 바뀐 행 수를 원표에 보존했다. [모델별·시드별 원표](per_seed.csv)",
"", "## 1초만 보았을 때도 같은 교사와 2%p 이내이면서 5배 이상 작은가", "",
"| 월 | 학생 | 파라미터 압축 | 1초 M2−학생 평균 (%p) | 시드 201·202·203·204·205의 격차 (%p) | 두 조건 통과 시드 |",
"|---|---|---:|---:|---|---:|"])
for month in ("202504","202505"):
    for arm in arms[1:]:
        g=[r for r in kpi if r["month"]==month and r["arm"]==arm]
        ratios=[float(r["param_ratio"]) for r in g]
        ratio_display = f"{min(ratios):.4f}" if min(ratios)==max(ratios) else f"{min(ratios):.4f}–{max(ratios):.4f}"
        diff=[float(r["M2_minus_student_pp"]) for r in g]
        passes=[r["seed"] for r in g if r["meets_both"]=="True"]
        report.append(f"| {month} | {labels[arm]} | {ratio_display}배 | {mean(diff):.2f} | {' / '.join(f'{v:.2f}' for v in diff)} | {len(passes)}/5 {'('+', '.join(passes)+')' if passes else ''} |")
report.extend(["", "격차를 계산할 때 교사도 똑같이 첫 1초만 보았다. 파라미터 비율은 반올림 전에 M2 파라미터 수를 학생 파라미터 수로 나눠 판정했다. 따라서 이 표는 동일한 1초 관측 계약의 별도 운용 감도 결과다. 원래 학교 시험의 파라미터 대비 성능 판정과 구분한다. [운용 KPI 원표](operational_kpi.csv)",
"", "## 실제로 측정한 모델 계산 시간", "",
"| 모델 | CPU 단건 중앙값 (ms, 5시드 평균) | CPU 단건 p95 (ms, 5시드 평균) |",
"|---|---:|---:|"])
for arm in arms:
    g=[r for r in cost if r["arm"]==arm]
    report.append(f"| {labels[arm]} | {avg(g,'p50_ms'):.4f} | {avg(g,'p95_ms'):.4f} |")
mismatches=sum(int(r["probe_replay_mismatches"]) for r in per)
checks=sum(int(r["probe_n"]) for r in per)
report.extend(["", "Mac arm64 CPU에서 단일 스레드, FP32, 배치 1로 측정했다. 2월 검증에서 서비스당 32개씩 뽑은 640개 흐름에 같은 1초 규칙을 적용했다. 모델당 64회 준비 후 동일한 입력 하나당 모든 모델의 실행 순서를 섞어 각 모델을 640회 측정했다. 입력 텐서는 미리 메모리에 올렸다. 여러 모델을 교대로 실행했고 다른 작업의 호스트 부하도 있었으므로 앞서 한 모델을 연속 실행해 측정한 수치와 직접 비교하기 어렵다. 단건 순전파는 패킷 수집·큐 대기·응답 전송 비용과 분리되어 있다. 타이머로 1,000ms를 기다리는 행의 응답은 그 뒤의 계산 시간만큼 더 늦어진다. 실시간 네트워크에서 1초 내 결과를 제공한다는 보장이나 전체 시스템 p95는 이 실험에서 관찰한 값이 아니다. [모델 지연 원표](cpu_latency.csv) · [측정 환경](cpu_latency_protocol.json)",
"", "## 재현과 범위", "",
f"새로 학습하거나 임곗값을 고르지 않았다. 평가하기 전에 모델 4종×5시드의 체크포인트, 입력 및 정책을 해시로 고정했다. 패킷이 잘리는 행 전부에 새 입력으로 모델을 직접 실행했고, 입력 텐서가 완전히 동일한 행에는 같은 체크포인트의 원래 예측을 사용했다. 각 모델·시드·월마다 바뀐 행과 그대로인 행에서 각각 256개씩 무작위로 뽑아 원래 입력을 다시 추론했다. 보관된 원래 예측과의 차이는 총 {mismatches:,}/{checks:,}개였다. 원래 예측 파일도 입력 ID·정답 순서 및 가중치 해시와 대조했다. 기존에 살핀 학교 시험 월을 다시 사용했으며 더 이른 시각으로 자른 입력에 맞춘 전용 학습은 수행하지 않았다. [동결 정책](protocol.json) · [추론·집계 코드](replay.py) · [초기 9월 관측 계약](../../../../research/2026-09-22_plan_support/04_팀공부용_핵심개념과실험해설.md)"])
(HERE/"RESULTS.md").write_text("\n".join(report)+"\n")
