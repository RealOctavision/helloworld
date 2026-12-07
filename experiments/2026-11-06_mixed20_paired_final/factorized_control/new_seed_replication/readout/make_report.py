"""Render the fixed, separate new-seed appendix from readout artifacts."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def records(path):
    with (HERE/path).open() as f: return list(csv.DictReader(f))
def num(row,k):return float(row[k])

summary=records("summary.csv")
effects=records("effects.csv")
kpis=records("kpi.csv")
ov=records("overlap.csv")
pop=json.loads((HERE/"populations.json").read_text())
bridge=records("bridge201/scores.csv")
bp=json.loads((HERE/"bridge201/provenance.json").read_text())
names={"202504":"학교 4월","202505":"학교 5월","S_May":"같은 5월 S"}
source_order=("202504","202505","S_May")
seeds=(206,207,208,209,210)
assert len(kpis)==30 and len(summary)==12 and len(effects)==18
def one(rows,**as_):
    hits=[r for r in rows if all(r[k]==v for k,v in as_.items())]
    assert len(hits)==1
    return hits[0]
def g(src,split="full"):return one(effects,source=src,split=split,metric="natural_f1")
def tally(src,split="full"):return sum(r["meets_both"]=="True" for r in kpis if r["source"]==src and r["split"]==split)
both=[]
for s in seeds:
    if all(one(kpis,seed=str(s),source=m,split="full")["meets_both"]=="True" for m in source_order[:2]):
        both.append(s)

report=["# 새 학습 시드 206–210을 사용한 저랭크 압축 재현",
"",f"원래 시드 201–205의 평가를 마친 다음, 연속된 다섯 새 시드로 교사·학생을 모두 다시 학습했다. 학교 4월에서 같은 시드 교사와의 평균 일반 Macro-F1 격차는 **{num(g('202504'),'M2_minus_DKD_pp'):.2f}%p**, 5월에서는 **{num(g('202505'),'M2_minus_DKD_pp'):.2f}%p**였다. 2%p 이내이면서 파라미터가 5배 이상 작은 시드는 4월 **{tally('202504')}/5**, 5월 **{tally('202505')}/5**였으며 두 월 모두 충족한 시드는 {', '.join(map(str,both)) if both else '없음'}이다.",
"","이 절의 평균은 206–210만을 사용한다. 각 시드에 대해 2025년 1월 서비스별 200개, 합계 4,000개를 원래 학교 추출법으로 다시 뽑았고 2월 검증 4,000개로만 교사와 학생 체크포인트를 선택했다. 학교 M2 학습과 4블록 저랭크 D_KD의 보정·증류 방식을 고정했다. 4·5월은 이전 연구에서도 사용한 평가월이므로 새로운 학습 추출·초기화에서 재현되는지를 보는 실험이다. 새 시드 합집합의 1월 고유 ID 18,543개 중 2,495개는 기존 201–205 학습 합집합에도 들어 있고 16,048개는 기존 다섯 시드 학습에 없던 행이다. 원래 시드 집계와 새 시드 집계를 합쳐 10개의 독립 코호트로 취급하지 않는다. [1월 시드 중복](../january_seed_overlap.json) · [학습 설계](../PROTOCOL.md) · [고정 평가 규칙](PROTOCOL.md)","",
"## 전체 평가행에서의 결과","","| 평가 자료 | 실제 평가 행 | 교사 일반 F1 | 학생 일반 F1 | M2−학생 (%p) | 교사 / 학생 균등 F1 | 교사 / 학생 정확도 | 동시 목표 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
for m in source_order:
    a=one(summary,source=m,split="full",arm="M2")
    b=one(summary,source=m,split="full",arm="D_KD")
    report.append(f"| {names[m]} | {int(a['n']):,} | {num(a,'natural_f1'):.2f} | {num(b,'natural_f1'):.2f} | {num(g(m),'M2_minus_DKD_pp'):.2f} | {num(a,'uniform_f1'):.2f} / {num(b,'uniform_f1'):.2f} | {num(a,'accuracy'):.2f} / {num(b,'accuracy'):.2f} | {tally(m)}/5 |")
report.extend(["","정답별 F1을 평균하기 전에 학교는 원래 행 빈도, S는 기존 서비스별 역표집 가중치를 사용했다. 균등 F1은 구한 혼동행렬의 실제 서비스 행을 정규화해서 다시 산출했다. 평균은 시드별 점수의 산술평균이며 모델 앙상블을 만들지 않았다. 5월 S는 65,270건, 기존 가중치 합 634,288에 해당하는 같은 망·같은 달 자료다.","",
"| 새 시드 | 학생 파라미터 / 교사 대비 축소 | 4월 M2 / 학생 (격차 %p) | 5월 M2 / 학생 (격차 %p) | 5월 S M2 / 학생 (격차 %p) |","|---:|---|---|---|---|"])
for s in seeds:
    cells=[]
    for m in source_order:
        r=one(kpis,source=m,split="full",seed=str(s))
        cells.append(f"{num(r,'M2'):.2f} / {num(r,'D_KD'):.2f} ({num(r,'M2_minus_DKD_pp'):+.2f})")
    report.append(f"| {s} | {int(r['student_params']):,} / {num(r,'param_ratio'):.5f}배 | "+" | ".join(cells)+" |")
report.extend(["","양의 격차는 학생이 교사보다 낮다는 뜻이다. 음의 격차는 학생이 그 시드의 교사보다 높은 경우다. 원래 학교 KPI는 파라미터 수의 압축을 말하며 패키지 바이트나 추론 속도를 이 비율로 대신하지 않는다. [전체 시드 원표](per_seed.csv) · [시드별 KPI](kpi.csv)","","## 새 학습·검증 흐름과 정확히 겹치는 입력을 모든 시드에서 함께 제외","",
f"다섯 1월 학습집합의 고유 ID는 {pop['n_unique_fit_ids']:,}개, 서로 다른 정규화 패킷 입력은 {pop['n_unique_fit_ppi']:,}개였다. 공통 2월 검증까지 포함한 고유 ID와 입력은 각각 {pop['n_unique_fit_val_ids']:,}개, {pop['n_unique_fit_val_ppi']:,}개다. 아래에서 ID 또는 입력값 전체가 하나라도 겹치는 행을 제외했다. 모든 모델에 동일한 마스크를 썼다. 공개 사전학습 원자료와의 정확한 중복, 같은 기기·사용자의 유사 세션까지 확인한 것은 아니다.","",
"| 자료 | 고유 ID 일치 행 | 3×30 입력 일치 행 | 둘 중 하나로 제외 | 남은 행 | 일반 F1 M2 / 학생 | 격차 (%p) | 동시 목표 |","|---|---:|---:|---:|---:|---:|---:|---:|"])
for m in source_order:
    overlap=one(ov,source=m,against="fit_val_union")
    a=one(summary,source=m,split="fit_val_clean",arm="M2")
    b=one(summary,source=m,split="fit_val_clean",arm="D_KD")
    report.append(f"| {names[m]} | {int(overlap['exact_id']):,} | {int(overlap['exact_ppi']):,} | {int(overlap['either']):,} | {int(a['n']):,} | {num(a,'natural_f1'):.2f} / {num(b,'natural_f1'):.2f} | {num(g(m,'fit_val_clean'),'M2_minus_DKD_pp'):.2f} | {tally(m,'fit_val_clean')}/5 |")
report.extend(["","S의 제외 후 점수는 살아남은 흐름에 원래 보정 가중치를 유지해 계산했다. 모집단을 새로 관측하거나 제외된 행의 값을 대치하지 않았다. [학습 시드·검증별 겹침](overlap.csv) · [표본 및 체크섬](populations.json)","","## 월별 격차의 불확실성","","| 평가 자료 | 대응 평균 격차 (%p) | 시드별 범위 | 날짜만 재표집한 95% 구간 | 시드와 날짜를 함께 재표집한 95% 구간 |","|---|---:|---|---|---|"])
for m in source_order:
    r=g(m)
    report.append(f"| {names[m]} | {num(r,'M2_minus_DKD_pp'):.2f} | {num(r,'min_seed_pp'):.2f} ~ {num(r,'max_seed_pp'):.2f} | [{num(r,'date_low'):.2f}, {num(r,'date_high'):.2f}] | [{num(r,'seed_date_low'):.2f}, {num(r,'seed_date_high'):.2f}] |")
report.extend(["","각 자료에서 같은 날짜 묶음·같은 시드를 모델끼리 대응시켜 2,000회 재표집했다. 고정된 5쌍을 놓고 날짜만 바꾸는 경우와 학습 시드도 함께 바꾸는 경우를 나누었다. 5시드와 관측 한 달을 재활용하는 감도 분석이므로 통계적 등가성·비열등성을 확정하기에는 부족하다. [지표별 구간과 시드 범위](effects.csv)","","## 기존 201번 시드에서 CPU / A100 학습 차이","",
f"원래 A100 시드 201과 그 시드를 같은 학교 방식으로 로컬 CPU에서 다시 학습한 M2만 따로 비교했다. 원래/로컬 PyTorch 버전은 각각 {bp['a100_torch']}, {bp['cpu_torch']}이며 2월이 선택한 epoch는 {bp['a100_selected_epoch']}, {bp['cpu_selected_epoch']}였다. 초기 상태 해시가 같은지 확인한 결과는 {bp['initial_state_hash_equal']}이다. 1월 ID·입력·정답과 검증 ID, 원 레시피는 대응한다. 하드웨어, 라이브러리, 난수·수치 경로가 동시에 바뀌므로 각 원인의 개별 효과로 나눌 수 없다.","",
"| 평가 | A100 학습 M2 일반 F1 | CPU 학습 M2 일반 F1 | CPU−A100 (%p) | 예측 일치율 |","|---|---:|---:|---:|---:|"])
for tag in ("bridge_feb","202504","202505"):
    b=one(bridge,source=tag,metric="natural_f1")
    report.append(f"| {names.get(tag,'2월 검증')} | {num(b,'a100'):.2f} | {num(b,'cpu'):.2f} | {num(b,'cpu_minus_a100_pp'):+.2f} | {num(b,'predictions_agree_pct'):.2f}% |")
report.extend(["","새 206–210 안의 교사와 학생은 모두 로컬 CPU이므로 그 안에서 대응 비교한다. 별도 201 교사는 원래 5시드와 새 5시드의 차이를 순수 시드 차이로 해석할 수 있는지 점검하는 용도다. [201 장치·소프트웨어 비교 원표](bridge201/scores.csv) · [스냅샷 근거](bridge201/provenance.json)"])
(HERE/"RESULTS.md").write_text("\n".join(report)+"\n")
