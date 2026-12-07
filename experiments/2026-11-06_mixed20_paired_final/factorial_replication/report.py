import csv
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
def load(f):
    with f.open() as q:return list(csv.DictReader(q))
def one(rs,**f):
    records=[r for r in rs if all(r[k]==v for k,v in f.items())]
    assert len(records)==1;return records[0]
ms=load(HERE/"summary.csv");eff=load(HERE/"effects.csv");kpi=load(HERE/"B_oldKD_kpi.csv")
original=load(HERE.parent/"evaluation/summary.csv")
old_per=load(HERE.parent/"evaluation/paired_effects.csv")
labels={"position_with_CE":"CE에서 구간 읽기 B−A","position_with_old_KD":"KD에서 구간 읽기 B−A","KD_on_global":"전체 평균 A에서 KD−CE","KD_on_position":"구간 B에서 KD−CE","position_by_KD_interaction":"상호작용 (B−A)KD−(B−A)CE","position_main_effect_mean":"읽기 방식 주효과 (CE·KD 평균)","KD_main_effect_mean":"KD 주효과 (A·B 평균)"}
def effect(month,term):return one(eff,month=month,contrast=term,metric="natural_f1")
def val(m,t):return float(effect(m,t)["new_mean_pp"])
r=["# 서로 다른 1월 학습 시드에서 패킷 구간·증류 2×2 효과 재현","",
f"206–210을 새로 학습한 뒤 두 달을 각각 평가했다. 일반 Macro-F1의 4월·5월 평균에서, CE 학생에 구간 평균(B)을 넣은 차이는 {val('202504','position_with_CE'):+.2f}·{val('202505','position_with_CE'):+.2f}%p였다. 같은 구간 B 구조에서 정답 학습에 기존 M2 증류를 더한 차이는 {val('202504','KD_on_position'):+.2f}·{val('202505','KD_on_position'):+.2f}%p였다.",
"", "원래 201–205의 A/B × CE/KD 구현과 학습 세팅을 바이트/코드 경로로 대조하고 20개 새 학생을 고정했다. 1월 서비스당 200개, 총 4,000개의 실제 원본 흐름과 2월 공통 검증 4,000개를 사용했다. 같은 시드에서 초기 가중치, 1,600회 배치·순서, 학습률, 체크포인트 선택 규칙이 일치한다. A는 전체 평균 4개 사본, B는 전체 평균과 연속한 세 10위치 구간 평균, 두 KD는 해당 시드 M2의 학습행 확률과 정답을 T=1, 50:50으로 섞었다. 새 M2는 원 학교 방식대로 CPU에서 학습한 교사다. 일반 F1은 서비스별 F1의 평균이고, 각 시드에서 따로 구한 뒤 평균했다. [설계·표적 해시](protocol.json) · [학습·검증 재현](lock.json)",
"", "| 모델 | 기존 201–205 4월 / 5월 일반 F1 | 새 206–210 4월 / 5월 일반 F1 | 새 4월 / 5월 균등 F1 | 새 4월 / 5월 정확도 |","|---|---:|---:|---:|---:|"]
for arm in ("A_CE","A_oldKD","B_CE","B_oldKD"):
    a,b=[one(ms,arm=arm,month=m) for m in ("202504","202505")]
    u,v=[one(original,arm=arm,month=m,split="school_full") for m in ("202504","202505")]
    r.append(f"| {arm} | {float(u['natural_f1_mean_pct']):.2f} / {float(v['natural_f1_mean_pct']):.2f} | {float(a['natural_f1']):.2f} / {float(b['natural_f1']):.2f} | {float(a['uniform_f1']):.2f} / {float(b['uniform_f1']):.2f} | {float(a['accuracy']):.2f} / {float(b['accuracy']):.2f} |")
r.extend(["","| 대응 비교 (일반 F1, %p) | 기존 4월 / 5월 | 새 4월 / 5월 | 새 양수 시드 4월 / 5월 | 새 시드×날짜 95% 구간 4월 / 5월 |","|---|---:|---:|---:|---|"])
for t,lab in labels.items():
    a,b=[effect(m,t) for m in ("202504","202505")]
    r.append(f"| {lab} | {float(a['old_mean_pp']):+.2f} / {float(b['old_mean_pp']):+.2f} | {float(a['new_mean_pp']):+.2f} / {float(b['new_mean_pp']):+.2f} | {a['positive_seeds']}/5 / {b['positive_seeds']}/5 | [{float(a['seed_date_low']):.2f}, {float(a['seed_date_high']):.2f}] / [{float(b['seed_date_low']):.2f}, {float(b['seed_date_high']):.2f}] |")
r.extend(["","상호작용 값은 ‘구간 읽기의 차이가 KD일 때 CE일 때보다 얼마만큼 달라졌는가’를 뜻한다. 두 그룹은 같은 4·5월 평가행을 사용하지만 학습행 표본·초기화 및 M2 학습 장치·소프트웨어가 다르다. 따라서 두 연구의 차이를 단일 변경 요인의 인과효과로 해석할 수 없다. 두 시드 집합의 숫자는 따로 표시했다. [새 시드별 모델 원점수](per_seed.csv) · [각 대조의 시드별 차이·2,000회 재표집 구간](effects.csv)",
"", "| 새 B_oldKD의 원 목표 | M2−학생 평균 (%p) | 시드 206–210 격차 (%p) | 2%p·5배 동시 통과 |","|---|---:|---|---:|"])
for m in ("202504","202505"):
    g=[u for u in kpi if u["month"]==m]
    assert len(g)==5
    gaps=" / ".join(format(float(u["gap_pp"]),".2f") for u in g)
    r.append(f"| {m} | {mean(float(u['gap_pp']) for u in g):.2f} | {gaps} | {sum(u['meets_both']=='True' for u in g)}/5 |")
r.extend(["","B 학생은 49,308개 파라미터로 695,593개 M2보다 14.11배 작다. 동일 시드에서 대응된 교사와의 격차로 두 조건을 판정했다. [원 목표 원표](B_oldKD_kpi.csv)"])
(HERE/"RESULTS.md").write_text("\n".join(r)+"\n")
