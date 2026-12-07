import csv
from pathlib import Path
from statistics import mean
from cutoffs import HERE
r=list(csv.DictReader((HERE/'scores.csv').open()))
ci=list(csv.DictReader((HERE/'paired_dates.csv').open()))
pops={'xs_202504':'XS 4월','xs_202505':'XS 5월','fresh_s_may':'S 5월'}
def points(pop,b,method='margin'):
    return [x for x in r if x['population']==pop and x['nominal']==str(b) and x['policy']==method]
def avg(rows,k):return mean(float(a[k]) for a in rows)
def interval(pop,b,contrast,metric='natural'):
    z=next(x for x in ci if x['population']==pop and x['nominal']==str(b) and x['seed']=='mean2' and x['contrast']==contrast and x['metric']==metric)
    return f"{float(z['point']):+.2f} [{float(z['low']):+.2f}, {float(z['high']):+.2f}]"
lines=['''# 53종에서 학생이 자신 없는 흐름을 골라 교사에게 넘긴 결과

동결한 단일 학생을 독립 배치하면서 2%p 격차를 넘는 문제에서 출발했다. **학생과 교사 둘 다 상주할 수 있을 때**, 학생이 53개 서비스 중 상위 두 개를 구분하기 어려운 흐름만 교사에게 보내는 방식을 별도로 실험했다. 확률 차이가 작은 흐름을 우선하면 같은 가중 호출률의 무작위 우회보다 효과가 컸다. 이전에 평가한 CESNET XS 4월·5월과 S 5월에서만 확인한 후향 결과다.

두 모델 모두 첫 30패킷 간격·방향·길이를 받아 재보정 전 53개 확률을 냈다. 기존 3월 PPI+CAPE 결합 교사(시드 501·502)와 같은 시드의 595,134개 큰 패턴 학생 가중치를 사용했다. 2024년 9월 22,189행과 11월 22,257행에서 매월의 역표집확률로 자연 빈도를 복원하고 두 달에 같은 비중을 주었다. 학생 확률 1위와 2위의 차이가 예산 문턱 이하인 경우에만 교사를 실행한다. 동점을 포함하고 다섯 운영점을 전부 보고했다. 25% 문턱은 501/502에서 0.471679/0.463290이다. 시험월의 실제 서비스, 가중치, 납부할 수 있는 호출 수는 시스템에 입력하지 않았다. 별도 외부 기관 및 봉인한 S 4월 모델 결과를 이 실험에 사용하지 않았다.

## 어느 만큼 호출했고 성능은 얼마나 유지됐나

같은 흐름에서 두 시드 각각 계산한 뒤 평균했다. 일반·균등·정확도는 %, 격차는 %p다. 원 교사 격차는 교사 일반 Macro-F1에서 해당 정책 일반 Macro-F1을 뺀 값이다.

| 표본 | 명목 교사 호출 | 실현 가중 호출 % | 표본 행 호출 % | 일반 | 균등 | 정확도 | 원 교사 격차 | 각 시드 격차 501 / 502 |
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
for p,title in pops.items():
    t=points(p,100)
    for b in (0,10,25,50,100):
        a=points(p,b)
        gaps=[float(j['natural'])-float(k['natural']) for j,k in zip(t,a)]
        lines.append(f"| {title} | {b}% | {avg(a,'weighted_call_pct'):.2f} | {avg(a,'call_pct'):.2f} | {avg(a,'natural'):.2f} | {avg(a,'uniform'):.2f} | {avg(a,'accuracy'):.2f} | {mean(gaps):.2f} | {gaps[0]:.2f} / {gaps[1]:.2f} |")
lines.append('''
명목 25% 문의 정책은 세 평가 표본×두 시드의 6개 조합 중 5개에서 점추정 격차가 2%p 이하였다. 시드별 날짜 95% 구간 상한도 2%p 이내였던 조합은 1/6이었다. 명목 50%에서는 실제 가중 호출이 45.92–47.77%였고 여섯 조합 모두 점추정과 개별 날짜 구간 상한이 2%p 이하였다. 시드와 월·자료는 같은 망의 반복 평가라서 여섯 독립 재현으로 해석하지 않는다.

## 같은 호출 예산을 무작위로 줬을 때와 비교

‘같은 가중 호출’은 모든 흐름에 동일한 문의 확률을 부여해 **같은 모집단 호출 수**를 기대할 때의 혼동표로 구했다. 비선형 F1은 기대 혼동표에서 계산했다. ‘같은 표본 호출’은 실제 문의 행 개수와 정확히 같은 수를 서비스명·확률에 독립적인 64비트 ID 해시로 뽑은 다섯 순열의 평균이다. 표집한 행과 실제 발생하는 흐름은 서비스별 빈도가 다르다. 두 무작위 대조를 함께 제시하는 이유다.

| 표본 | 문의 예산 | 학생 대비 일반 Δ와 날짜 95% | 같은 가중 호출 무작위 대비 Δ | 같은 표본 호출 해시 평균 대비 Δ |
|---|---:|---:|---:|---:|''')
for p,title in pops.items():
    for b in (10,25,50):
        lines.append(f"| {title} | {b}% | {interval(p,b,'minus_student')} | {interval(p,b,'minus_population_matched_random')} | {interval(p,b,'minus_mean_count_matched_hash')} |")
lines.append('''
0·10·25·50·100%는 모두 고정한 운영점이다. 1,000번씩 같은 UTC 날짜를 두 모델·두 시드에서 함께 복원추출했다. 같은 53종이 모두 남아 있는 재표집에서만 Macro-F1을 계산했고 유효 반복 수도 원표에 기록했다. 이 구간은 미래 기관의 오차 범위를 뜻하지 않는다.

## 교사도 오류를 만들 수 있다

S 5월에서 25% 정책이 원 학생의 오답을 정답으로 바꾼 표본은 501에서 7,175건, 502에서 7,473건이었다. 반대로 학생이 맞힌 행을 교사가 틀린 경우도 2,543/2,242건 있었다. 전체 오류 감소와 어느 서비스에서 오탐이 생겼는지를 따로 봐야 한다. S 5월의 실제 Hangouts는 105건으로, TP/FP에는 표집한 행의 실제 개수, 정밀도·재현율 및 오탐/10만에는 가중치를 사용했다.

| S 5월 예산 | 시드 | H 정탐 | H 오탐 | 정밀 % | 재현 % | H 오탐/10만 | Google 웹 / 배경 / YouTube 기여(전체 10만당) |
|---|---|---:|---:|---:|---:|---:|---|''')
for b in (0,10,25,50,100):
    for q in points('fresh_s_may',b):
        triple=' / '.join(f"{float(q[n+'_FP_per_100k']):.2f}" for n in ('google-www','google-background','youtube'))
        lines.append(f"| {b}% | {q['seed']} | {int(float(q['raw_H_tp']))} | {int(float(q['raw_H_fp']))} | {float(q['H_precision']):.2f} | {float(q['H_recall']):.2f} | {float(q['H_FP_per_100k']):.2f} | {triple} |")
lines.append('''
25% 정책은 S 5월에서 Hangouts 정탐을 60/65→75/75건으로 늘렸다. 같은 정책이 5월 XS에서는 가중 오탐을 학생 대비 121.58→129.10건/10만으로 늘렸다. 전체 F1이 좋아진다는 사실만으로 지속적인 Hangouts 오탐 감소를 보장하지 않는다.

## 실제 비용과 적용 범위

교사 신경망은 3,504,162개, 학생은 595,134개로 단독 학생의 신경망 계수는 약 5.89배 적다. 혼합 시스템에서 양쪽 계수 합은 4,099,296개이고 실제 가중치 파일은 시드당 합계 21,015,838바이트다. 교사와 학생 단독의 파일 크기는 각각 18,558,778 및 2,457,060바이트다. 각 개발월에서 복원 가중치에 비례해 256건씩 뽑아 측정한 512건(500개 고유)에서 명목 25%로 실제 교사를 146/138회 호출했다. CPU 한 스레드에서 교사 단독 평균 1.978/1.968ms, 문턱 혼합 평균 1.131/1.095ms였다. p95는 2.259/2.268ms에서 2.681/2.690ms로 길어졌다. 호출한 흐름에서는 두 모델이 순차 실행되기 때문이다. 이 실측은 가중치를 이미 메모리에 올렸고 교사가 같은 프로세스에 있는 경우다. 실제 교사가 원격이면 요청 전송·서버 대기·응답 시간을 더 측정해야 한다.

학습 결과의 일치 여부는 같은 6개 표본×시드에서 전체 ID, 학생·교사의 기존 동결 예측을 다시 맞춰 확인했다. 실운영 확인 시 배치와 단건 연산의 수치차로 시드 502의 10% 문턱과 정확히 같은 한 개발 행은 문의 여부가 달랐고 최종 정답은 같았다. sklearn으로 30개 원판정·혼합 셀을 독립 계산한 최대 일반 F1 차이는 0.000000000000121%p였다. 기존 프로젝트 학습·문턱 선택·봉인 자료의 변경은 없었다.

[실험 전 정한 상세 조건](PLAN.md) · [동결된 개발 문턱과 자료 해시](cutoffs.json) · [개별 시드 및 무작위 다섯 순열 전체](scores.csv) · [53개 서비스](services.csv) · [Hangouts 오탐 출처](sources.csv) · [일자별 짝비교와 구간](paired_dates.csv) · [독립 수치 검산](verification.json) · [실제 배포 지연](latency/RESULTS.md)
''')
(HERE/'RESULTS.md').write_text('\n'.join(lines))
