"""Korean appendix for the last matched-update teacher control."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(f):
    with (HERE/f).open() as s:return list(csv.DictReader(s))
def one(rows,**fil):
    rr=[r for r in rows if all(r[k]==v for k,v in fil.items())];assert len(rr)==1;return rr[0]
def passing(source,split,ref):
    return sum(r["pass_both"]=="True" for r in goal if r["source"]==source and r["split"]==split and r["reference"]==ref)
def gap(source,split,ref):
    return one(eff,source=source,split=split,contrast=ref+" minus I_KD_50",metric="natural_f1")
def fmt(x,k):return float(x[k])
ms=read("summary.csv");goal=read("kpi.csv");eff=read("effects.csv")
assert len(goal)==60 and len(eff)==54 and len(ms)==18
labels={"202504":"학교 4월","202505":"학교 5월","S_May":"같은 5월 S"}
org="M2";strong="M2_KD_50";student="I_KD_50"
r=["# 새 5개 학습 시드에서 교사에도 같은 1,600회 추가 증류를 허용한 대조","",
f"4월과 5월의 장기 저랭크 학생은 원래 동결 교사를 기준으로 5개 시드 모두 2%p·5배 목표를 충족했다. 같은 추가 업데이트를 받은 전체 크기 교사를 기준으로 하면 4월 **{passing('202504','full',strong)}/5**, 5월 **{passing('202505','full',strong)}/5**였다. 이 강화 교사−학생의 5시드 평균 일반 Macro-F1 차이는 4월 **{fmt(gap('202504','full',strong),'delta_pp'):+.2f}%p**, 5월 **{fmt(gap('202505','full',strong),'delta_pp'):+.2f}%p**였다. 양수는 교사가 앞선다는 뜻이다.",
"", "새 206–210의 원래 M2·짧은 저랭크 학생·긴 저랭크 학생 결과 확인 후 설계한 보완 비교다. 201–205에서 이미 썼던 동일 교사 연장 학습 과정을 206–210에 그대로 적용했다. 새 시드의 각 원래 M2가 1월 학습 4,000개에 낸 확률을 교사와 학생이 같이 사용했다. 전체 크기 교사는 원래 M2에서, 학생은 그 M2를 640개 기존 행으로 저랭크 초기화한 상태에서 시작한다. 동일한 4,000개·미니배치 순서, 50 epoch·1,600회, AdamW 0.003, 5 epoch warmup, T=2, 정답과 원교사 KL을 50:50으로 학습하고, 같은 2월 4,000개로 체크포인트를 선택했다. 모델당 실제 연산량과 학생의 추가 보정 비용은 다르다. [사후 대조 규약](../PROTOCOL.md) · [모델별 학습·선택 기록](../training_lock.json)",
"", "## 세 모델이 같은 행을 분류한 결과","",
"| 자료 | 범위 | 행 | 원 M2 일반 F1 | 강화 M2 일반 F1 | 저랭크 학생 일반 F1 | 원 교사 기준 동시 통과 | 강화 교사 기준 동시 통과 |",
"|---|---|---:|---:|---:|---:|---:|---:|"]
for m,label in labels.items():
    for sp,name in (("full","전체"),("fit_val_clean","학습·검증 중복 제거")):
        a,t,st=[one(ms,source=m,split=sp,arm=arm) for arm in (org,strong,student)]
        r.append(f"| {label} | {name} | {int(st['n']):,} | {fmt(a,'natural_f1'):.2f} | {fmt(t,'natural_f1'):.2f} | {fmt(st,'natural_f1'):.2f} | {passing(m,sp,org)}/5 | {passing(m,sp,strong)}/5 |")
r.extend(["","후속 두 기준을 같은 학생에 각각 적용했다. 교사와의 2%p 격차는 ‘교사 − 학생 ≤ 2’이며 학생이 교사를 이긴 경우에도 충족한다. 각 시드의 실제 파라미터로 5배 압축 여부를 함께 판단했다. S는 이미 본 같은 CESNET 망·같은 5월의 별도 표본이며 서비스별 역표집 가중치를 적용했다. [시드별 KPI](kpi.csv) · [오염 제거 규칙 및 분모](../../readout/overlap.csv)",
"", "| 새 시드 | 학생 파라미터 / 압축 배수 | 4월 원 교사−학생 / 강화 교사−학생 | 5월 원 교사−학생 / 강화 교사−학생 | S 원 교사−학생 / 강화 교사−학생 |",
"|---:|---|---:|---:|---:|"])
for s in range(206,211):
    pair=[]
    for m in labels:
        a,t=[one(goal,source=m,split="full",seed=str(s),reference=q) for q in (org,strong)]
        pair.append(f"{fmt(a,'gap_pp'):+.2f} / {fmt(t,'gap_pp'):+.2f}")
    r.append(f"| {s} | {int(t['params']):,} / {fmt(t,'ratio'):.5f}배 | "+" | ".join(pair)+" |")
r.extend(["","## 시드·날짜 변동과 보조 지표","",
"| 일반 Macro-F1 대비 (%p) | 자료 | 5시드 평균 | 양수 시드 | 같은 모델에 날짜만 재표집한 95% 구간 | 시드×날짜 95% 구간 |",
"|---|---|---:|---:|---|---|"])
for term,title in ((org+" minus "+student,"원 교사−학생"),(strong+" minus "+student,"강화 교사−학생"),(strong+" minus "+org,"강화 교사−원 교사")):
    for m,label in labels.items():
        e=one(eff,source=m,split="full",contrast=term,metric="natural_f1")
        r.append(f"| {title} | {label} | {fmt(e,'delta_pp'):+.2f} | {e['positive_seeds']}/5 | [{fmt(e,'date_low'):.2f}, {fmt(e,'date_high'):.2f}] | [{fmt(e,'seed_date_low'):.2f}, {fmt(e,'seed_date_high'):.2f}] |")
r.extend(["","| 자료 | 서비스 균등 F1 (원 M2 / 강화 M2 / 학생) | 정확도 (원 M2 / 강화 M2 / 학생) |","|---|---:|---:|"])
for m,label in labels.items():
    zs=[one(ms,source=m,split="full",arm=t) for t in (org,strong,student)]
    r.append(f"| {label} | "+" / ".join(f"{fmt(z,'uniform_f1'):.2f}" for z in zs)+" | "+" / ".join(f"{fmt(z,'accuracy'):.2f}" for z in zs)+" |")
r.extend(["","모든 체크포인트는 2월 검증으로 선택했다. 이번 비교를 설계할 때는 이전 모델들의 4월·5월·S 결과를 이미 알고 있었고, 다섯 학습 시드는 같은 1월 모집단과 같은 2월 검증 표본을 공유한다. 각각의 평가 시점에서 2,000회 재표집한 구간은 월·시드 민감도를 나타낸다. 두 비교를 분리하면 ‘학교의 원래 교사에 근접한다’와 ‘추가 학습 기회까지 맞춘 전체 크기 모델에 근접한다’는 주장을 구분할 수 있다. [전체 시드의 일반·균등 F1·정확도](per_seed.csv) · [모든 대응 구간](effects.csv)"])
(HERE/"RESULTS.md").write_text("\n".join(r)+"\n")
