"""Summarize the actual frozen fit and target artifacts, independently of month scores."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
lock=json.loads((HERE/"training_lock.json").read_text())
target=json.loads((HERE/"target_lock.json").read_text())
design=json.loads((HERE/"design_lock.json").read_text())
records=lock["outputs"]
assert len(records)==10
with (HERE/"target_profiles.csv").open() as f:profiles=list(csv.DictReader(f))
r=["# 최종 압축 학생에게 주는 교사 확률 교체 — 학습 기록","",
"기존 1월 정제 풀에서 시드별로 뽑은 4,000건·동일한 학생 구조·초기 상태와 학습 시간표를 유지하고, 원 M2 대신 같은 시드의 추가 학습 M2가 계산한 정답 분포를 공급했다. 기존 I_KD_50과 교체 학생 한 쌍의 차이는 학습행 4,000건에 준 소프트 표적이다. 저랭크 초기 모델(D0)과 그 보정은 계속 원 M2에 기반한다. 10개 학생을 전부 잠근 뒤 월별 점수를 계산하도록 분리했다.",
"", "## 어떻게 비교했나", "",
"- 201–205는 기존 학교 M2(A100 학습), 206–210은 기존 학교 훈련법을 로컬 CPU에서 재현한 M2를 기반으로 한다. 각 시드의 강화 M2_KD_50은 같은 1월 4,000개와 원 M2의 인샘플 분포로 1,600회 더 학습하고 2월에서 선택한 전체 크기 교사다. 두 교사의 라벨 수는 같고 강화 교사를 만드는 추가 연산·선택 비용은 다르다.",
"- 학생은 해당 시드의 640개 1월 보정 행으로 만든 원 D0의 모든 가중치, 랭크, 버퍼를 다시 읽었다. 기존 I_KD_50과 같은 초기 2월 점수·D0 파일 SHA, 정확히 같은 배치 순서 SHA, 50 epoch·1,600회, 학습률 0.003, 5 epoch warmup을 모두 검증했다. 새 학생도 정답 CE 50%, T=2의 교사 KL×4 50%로 학습했다. 2월 4,000건의 일반 Macro-F1, 동점시 낮은 CE 및 더 이른 epoch로 0~50 중 하나를 골라 다시 불러 점수를 확인했다.",
"- 원 M2의 보관 로짓을 원래 모델의 같은 4,000행 추론과 대조했다. 강화 교사의 4,000×20 로짓을 새로 계산하고 83행의 순서를 다시 섞은 배치 재생으로 확인했다. 파일·학습 ID·정답·패킷 입력의 순서·교사 체크포인트·원/새 표적 SHA를 고정했다. 두 교사가 모두 같은 학습행에 대해 내놓은 예측이다.",
"- 신규 시드의 동일 업데이트 교사 기준 2/5 통과라는 결과를 본 뒤 요청된 한 후보를 수행했다. 학습 도중 교체 학생은 시험 월에 적용하지 않았다. 기존 학교 대표 모델의 지정과 원래 보완 비교를 보존한다. [사후 규약](PROTOCOL.md) · [사전 설계 잠금](design_lock.json) · [전체 체크포인트 잠금](training_lock.json)",
"", "## 1월 소프트 표적의 실제 차이", "",
"정답률은 argmax로 계산했고 ‘정답 확률’은 해당 서비스에 배정된 확률의 평균이다. T=2는 실제 학생이 KL에서 본 분포다. 아래 수치는 각 시드의 4,000건에서 계산하고 시드 5개를 평균한 값이다. 학생의 다른 월 분류 점수와 구분한다.",
"", "| 묶음 | 표적을 만든 교사 | 1월 argmax 정답률 | T=1 정답확률 | T=2 정답확률 | T=2 엔트로피(nat) |",
"|---|---|---:|---:|---:|---:|"]
for label,a,b in (("원 시드",201,205),("새 시드",206,210)):
    for key in ("M2","M2_KD_50"):
        z=[x for x in profiles if a<=int(x["seed"])<=b and x["teacher"]==key]
        avg=lambda name:mean(float(x[name]) for x in z)
        r.append(f"| {label} {a}–{b} | {key} | {avg('top1_accuracy_pct'):.2f}% | {100*avg('mean_true_probability_T1'):.2f}% | {100*avg('mean_true_probability_T2'):.2f}% | {avg('mean_entropy_nats_T2'):.3f} |")
r.extend(["","[시드별 표적 분포](target_profiles.csv) · [패킷·가중치·확률 해시 및 원 교사 수치 재생 오차](target_lock.json)","","## 열 개의 학생 학습과 검증 선택","",
"| 시드 | 학생 파라미터 | 두 교사의 1월 예측 불일치 건/4,000 | T=2 평균 총변동거리 | 원 I_KD_50 2월 F1 | 교체 학생 2월 F1 | 선택 epoch |",
"|---:|---:|---:|---:|---:|---:|---:|"])
for seed in range(201,211):
    s=str(seed);t=target["outputs"][s];m=records[s]
    root=HERE.parents[3]
    paths=design["references"][s]
    refmeta=json.loads((root/paths["ref_detail"]["path"]).read_text())
    old=refmeta["outputs"]["I_KD_50"] if seed<=205 else refmeta["result"]
    r.append(f"| {s} | {m['params']:,} | {t['teachers_top1_disagree']:,} | {t['avg_T2_total_variation']:.4f} | {100*old['selected_val']['f1']:.2f} | {100*m['selected_val']['f1']:.2f} | {m['epoch']} |")
r.extend(["","T=2 평균 총변동거리는 각 흐름의 두 20차원 분포 차이 절댓값을 더하고 2로 나눈 뒤 평균한 값이다. 0이면 분포가 같고 1이면 질량이 완전히 갈린다. 2월은 모델 선택에 이미 사용됐다. 따라서 교사 교체의 최종 효과는 별도의 같은 행 4월·5월·S 판독에서 판단한다."])
(HERE/"TRAINING.md").write_text("\n".join(r)+"\n")
