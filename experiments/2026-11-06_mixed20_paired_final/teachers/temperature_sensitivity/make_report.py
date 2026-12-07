"""Generate the sensitivity table and decision from the saved fixed-order inference outcomes."""
import csv
import json
from pathlib import Path
from statistics import mean
OUT=Path(__file__).resolve().parent
NAMES={"B_oldKD":"기존 M2","B_strictKD":"동일 4천 교사","B_newKD":"확대 교사 301"}
POLICIES=("fixed_T1","fixed_T2","fixed_T4","feb_shared","feb_per_seed")
LABELS=("고정 T=1","고정 T=2","고정 T=4","2월 5시드 공통 선택","2월 시드별 선택")


def csv_rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def main():
    groups=csv_rows("summary.csv")
    effects=csv_rows("paired_effects.csv")
    profiles=csv_rows("target_profiles.csv")
    sel=json.loads((OUT/"selection_lock.json").read_text())
    sejs=json.loads((OUT/"per_seed_lock.json").read_text())
    tvalues=[];profile=[]
    for a,n in NAMES.items():
        c=sel["choices"][a]["february"]
        tvalues.append("|"+n+"|"+"|".join(f"{r['feb_natural_pct']:.3f}" for r in c)+"|"+str(sel["choices"][a]["chosen_temperature"])+"|"+
            ", ".join(str(sejs["choices"][a][str(s)]) for s in range(201,206))+"|")
        profile.append("|"+n+"|"+"|".join(f"{mean(float(r['mean_entropy_nats']) for r in profiles if r['source']==a and int(r['temperature'])==t):.3f}"
                                           for t in (1,2,4))+"|")
    header=["|교사|온도 결정|4월 일반 F1(%)|5월 일반 F1(%)|4월/5월 T=1 대비 (%p)|4월/5월 정답학습 대비 (%p)|",
            "|---|---|---:|---:|---:|---:|"]
    compare=["|시드별 2월 선택, 앞 교사−뒤 교사|4월 차이 %p [날짜 95%구간]|4월 양수 시드|5월 차이 %p [날짜 95%구간]|5월 양수 시드|",
             "|---|---:|---:|---:|---:|"]
    for a,n in NAMES.items():
        for policy,label in zip(POLICIES,LABELS):
            rg=sorted([x for x in groups if x['split']=='school_full' and x['source']==a and x['policy']==policy],key=lambda r:r['month'])
            assert len(rg)==2
            am,mm=[float(r["natural_f1_mean_pct"]) for r in rg]
            dt=[float(r["delta_natural_vs_T1_pp"]) for r in rg]
            dc=[float(r["delta_natural_vs_CE_pp"]) for r in rg]
            header.append(f"|{n}|{label}|{am:.3f}|{mm:.3f}|{dt[0]:+.3f} / {dt[1]:+.3f}|{dc[0]:+.3f} / {dc[1]:+.3f}|")
    for a,b in (("B_strictKD","B_oldKD"),("B_newKD","B_oldKD"),("B_newKD","B_strictKD")):
        rg=sorted([r for r in effects if r["left"]==a and r["right"]==b and r["split"]=="school_full" and r["policy"]=="feb_per_seed"],key=lambda r:r['month'])
        assert len(rg)==2
        parts=[]
        for r in rg:
            parts.append(f"{float(r['mean_natural_delta_pp']):+.3f} [{float(r['day_95low']):+.3f}, {float(r['day_95high']):+.3f}]|{r['positive_seeds']}/5")
        compare.append(f"|{NAMES[a]} − {NAMES[b]}|"+"|".join(parts)+"|")
    kpi=[r for r in groups if r["split"]=="school_full" and r["policy"]=="feb_per_seed"]
    text="""# 증류 온도 민감도 — 같은 혼합20 B-위치 학생

이 실험은 T=1 주실험을 본 뒤, ‘더 강한 교사에서 학생 성능이 낮은 것은 온도를 하나로 고정했기 때문일까?’를 검사한 후속 실험이다. 원래 35개 주실험의 가중치와 선정은 고정했다. 시험에 가장 유리한 온도를 고르는 방법은 사용하지 않았다.

## 설계

- 학생 B의 구조·초기값·학습 4,000행·배치순서·50 epoch(1,600회)·정답 CE·알파 0.5·2월 검증 선정은 주실험과 같고, 증류 온도 T만 1·2·4로 바꿨다. 각 시드 201~205, 각 교사에 대해 T=2/4를 처음부터 학습해 신규 본학습 30개를 얻었다. 공개 2022 인코더 외 4,000개 라벨만으로 만든 strict 교사의 자기 이웃 제외 및 교차적합 선형 표적, 확대 교사의 추가 학습 라벨·교사 고정 시드 301은 이전과 같다.
- 주실험 T=1 체크포인트 15개를 재사용했다. 별도 검증용 기존 교사 T=1, 시드 201 1회는 원래 학습의 50개 epoch 검증기록, 선택 가중치 파일 SHA, 시작 가중치·학습순서·학습행 SHA까지 일치했다. 온도 수식은 누적 KL과 직접 대조했다.
- 각 상태의 교사 확률 p를 p^(1/T) 후 정규화하고 학생 logits/T의 분포와 KL을 계산했다. 손실은 0.5 CE + 0.5 T² KL이다. 추론/일반 F1 산출은 순수 학생 argmax로 한다.
- 각 온도 안에서 원 프로토콜대로 2월 일반 F1 최대인 epoch를 고른다. 세 온도의 고정 결과를 함께 보고, 추가 정책도 각각 표시한다. ‘시드별’은 교사별로 같은 학생 시드의 2월 F1, 낮은 CE, 이른 epoch, 낮은 T 순으로 선택했다. ‘공통’은 교사별 다섯 시드의 평균으로 같은 순서를 적용했다. 모든 선택과 체크포인트 해시를 시험 추론 전에 저장했다. 반복해서 평가해 온 같은 CESNET 망의 4·5월 결과로, 전향 독립 테스트는 아니다.

## 2월 검증에 의한 온도 선택

|교사|T1 검증 평균 F1 (%)|T2|T4|공통 T|시드 201~205별 T|
|---|---:|---:|---:|---:|---|
"""+"\n".join(tvalues)+"""

아래는 학습 흐름에서 교사가 준 20개 서비스 확률의 평균 엔트로피(자연로그 단위)다. 값이 커지면 표적이 여러 서비스에 좀 더 분산된다. 같은 T에서 확률의 선명도, 틀린 사례와 분포, 기존 학습 월은 교사에 따라 다르다.

|교사|T1|T2|T4|
|---|---:|---:|---:|
"""+"\n".join(profile)+"""

## 원래 학교 전체 평가행

4월 379,194건, 5월 365,258건이다. 각 시드에서 측정 후 다섯 시드 평균을 낸 일반 Macro-F1이다. 모든 숫자는 동일 B 학생을 독립적으로 훈련한 결과이며 CE는 동일 위치 학생의 정답 단독 학습이다.

"""+"\n".join(header)+"""

## 교사 간 비교

"""+"\n".join(compare)+"""

확대 교사가 학생에게 주는 이득은 증류 온도에 따라 방향이 바뀌었다. 같은 B 학생에 T=1만 적용하면 기존 M2가 두 달 모두 우세했지만, 두 교사 모두 T=4로 가르치면 확대 교사가 4월 1.113%p, 5월 1.224%p 앞섰다. 시드별로 2월 검증 점수만 보고 온도를 골라도 확대 교사의 우세가 두 달에 4개 시드씩 남았다. 확대 교사의 T=1 표적은 평균 엔트로피가 세 교사 중 가장 낮았다. 관측값은 표적을 부드럽게 주는 방법이 중요함을 지지한다. 이 비교만으로 표적 분포의 어느 성분이 원인인지 특정할 수 있는 범위는 제한된다.

동일 4천 라벨 교사의 결과는 선정 규칙까지 밝혀야 한다. 모든 시드에 같은 T=4를 적용하면 기존 M2(T=4)보다 두 달 모두 약 0.6%p 높았고, 각 시드에서 2월 점수로 따로 고르면 각각 0.383%p, 0.324%p 낮아졌다. 5개 시드에 대한 순위와 원래 학교의 2%p 목표는 구분해 보고한다.

날짜 구간은 같은 데이터 월 안에서 날짜별 혼동행렬을 대응 재표집 2,000회하고, 매 회 다섯 고정 시드의 점수 차를 평균한 탐색적 백분위 95%구간이다. 여러 온도·교사를 비교한 다중비교 보정이나 향후 새로운 망에서의 예측구간으로 해석하지 않는다.

## 학교의 목표와 재현 범위

모든 B 학생은 배포 파라미터 49,308개(기존 M2 695,593개 대비 14.11배 축소)로 동일하다. 확대 교사가 추가로 본 학습 라벨은 학생에게 직접 준 4,000개와 별개이므로 엄격 라벨 예산의 성적으로 집계하지 않는다.
"""
    for r in kpi:
        text+=f"\n- {NAMES[r['source']]}·{r['month'][4:]}월 시드별 2월 선택 기준, M2−학생 일반 F1은 {float(r['M2_minus_student_natural_pp']):.3f}%p이며 2%p 이내인 시드는 {r['M2_gap_le_2_seed_count']}/5다."
    text+="""

전체 지표(자연·서비스 균등 F1·정확도)와 학교 전체/공통 비중복 표본은 summary.csv 및 per_seed.csv, 교사 간 고정온도·공통선택·시드별선택 차이는 paired_effects.csv 및 paired_seeds.csv에 있다. protocol.json과 per_seed_amendment.json은 알고리즘과 온도 선택 규칙, selection_lock.json과 per_seed_lock.json은 2월에서 잠근 실현 선택이다. 원자료와 주실험 스크립트는 변경하지 않았다. train_temperatures.py queue 이후 evaluate_temperatures.py, target_entropy.py, make_report.py 순서로 새 실행 폴더에서 재현할 수 있다.
"""
    (OUT/"README.md").write_text(text)
if __name__=="__main__":main()
