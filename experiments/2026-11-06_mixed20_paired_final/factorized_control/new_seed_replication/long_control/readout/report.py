import csv
from pathlib import Path
import json
import statistics

HERE=Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))
def one(rs,**f):
    hits=[r for r in rs if all(r[k]==v for k,v in f.items())]
    assert len(hits)==1;return hits[0]
src={"202504":"학교 4월","202505":"학교 5월","S_May":"같은 5월 S"}
ms=read("summary.csv");effects=read("effects.csv");kpi=read("kpi.csv")
def fx(m,name):return one(effects,source=m,split="full",contrast=name,metric="natural_f1")
def npass(m,split="full"):return sum(r["meets_both"]=="True" for r in kpi if r["source"]==m and r["split"]==split)
d={m:fx(m,"M2 minus I_KD_50") for m in src}
l={m:fx(m,"I_KD_50 minus D_KD") for m in src}
assert len(kpi)==30 and len(effects)==36 and len(ms)==18
r=["# 새 206–210 시드의 저랭크 장기 증류 보완 결과","",
f"기존 1월 정제 풀에서 시드마다 고른 4,000건으로 교사와 학생을 학습했을 때 장기 증류 학생(I_KD_50)은 4월·5월에 같은 시드 교사와 평균 {float(d['202504']['mean_pp']):.2f}·{float(d['202505']['mean_pp']):.2f}%p 격차(M2−학생)를 기록했다. 시드별 2%p·5배 목표 동시 달성은 {npass('202504')}/5·{npass('202505')}/5였다. 새 시드의 사전 지정 주모델 D_KD는 별도로 보고한다.",
"", "원래 201–205에서 이미 시도한 I_KD_50 설정을 새 시드 결과를 채점하기 전에 추가로 고정했다. I_KD_50은 같은 D0 초기 모델과 같은 M2 확률, 같은 4,000개 1월 정답으로 학습한다. 주모델 D_KD와 비교해 학습을 20 epoch·640회에서 50 epoch·1,600회로 늘렸고 최대 학습률도 0.0002에서 0.003으로, warmup도 2에서 5 epoch로 바꾸었다. 따라서 측정된 차이는 이 묶음의 효과다. 체크포인트는 같은 2월 검증으로 선택했다. 201–205와 206–210의 결과를 합쳐 시드를 선택하거나 평균하지 않았다. [후속 설정](../PROTOCOL.md) · [숫자 보기 전 동결한 설계](../design_lock.json) · [평가 직전 5개 가중치](../lock.json)",
"", "## 같은 흐름에서 비교한 세 모델","",
"| 자료 | 범위 | 행 | M2 일반 F1 | 짧은 학생 | 긴 학생 | 긴 학생 균등 F1 / 정확도 | 2%p·5배 통과 |","|---|---|---:|---:|---:|---:|---:|---:|"]
for m,label in src.items():
    for sp,title in (("full","전체"),("fit_val_clean","새 학습·검증 입력 중복 제외")):
        t,b,i=[one(ms,source=m,split=sp,arm=a) for a in ("M2","D_KD","I_KD_50")]
        r.append(f"| {label} | {title} | {int(i['n']):,} | {float(t['natural_f1']):.2f} | {float(b['natural_f1']):.2f} | {float(i['natural_f1']):.2f} | {float(i['uniform_f1']):.2f} / {float(i['accuracy']):.2f} | {npass(m,sp)}/5 |")
r.extend(["","새 5시드 학습 ID·정규화 PPI와 공통 검증의 합집합으로 동일 행을 제외했다. S는 이전 연구에서 사용한 같은 망의 5월 별도 표본 65,270건이다. 원 서비스별 역표집 가중치로 점수를 냈다. [새 시드 노출 대조](../../readout/overlap.csv) · [세 모델 시드별 원표](per_seed.csv)","","| 시드 | 학생 파라미터 / 배수 | 4월 M2−긴 학생 | 5월 M2−긴 학생 | S M2−긴 학생 | 4월 / 5월 긴−짧은 학생 |","|---:|---|---:|---:|---:|---:|"])
for seed in range(206,211):
    a,b,c=[one(kpi,source=m,split="full",seed=str(seed)) for m in src]
    r.append(f"| {seed} | {int(a['student_params']):,} / {float(a['param_ratio']):.5f}배 | {float(a['M2_minus_long']):+.2f} | {float(b['M2_minus_long']):+.2f} | {float(c['M2_minus_long']):+.2f} | {float(a['long_minus_short']):+.2f} / {float(b['long_minus_short']):+.2f} |")
r.extend(["","## 훈련 시드·날짜에 따른 편차","",
"| 자료 | M2−긴 학생, 평균과 시드×날짜 95% 범위 (%p) | 긴 학생이 M2보다 높은 시드 | 긴−짧은 학생, 평균과 시드×날짜 95% 범위 (%p) | 긴 학생이 짧은 학생보다 높은 시드 |","|---|---|---:|---|---:|"])
for m,label in src.items():
    a,b=d[m],l[m]
    wins=sum(float(row["M2_minus_long"])<0 for row in kpi if row["source"]==m and row["split"]=="full")
    def value(z):return f"{float(z['mean_pp']):+.2f} [{float(z['seed_date_low']):.2f}, {float(z['seed_date_high']):.2f}]"
    r.append(f"| {label} | {value(a)} | {wins}/5 | {value(b)} | {b['positive_seeds']}/5 |")
r.extend(["","모델 가중치는 재학습 없이 고정해 전체·중복제외 표에 공통 사용했다. 같은 5개 모델을 놓고 날짜만 2,000회 재표집한 결과와 시드·날짜를 함께 재표집한 결과를 모두 공개한다. 같은 테스트 월을 거듭 사용했으므로 외부 독립 실증이나 모집단 비열등성 확정에는 쓰지 않는다. [대응 효과와 구간](effects.csv) · [KPI](kpi.csv)"])
(HERE/"RESULTS.md").write_text("\n".join(r)+"\n")
