import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from core import HERE,MONTHS,ORIGINS,SEEDS,cohorts,write_csv
METHODS=['linear','prefix3_ce','prefix3_kd']
MNAME={'linear':'교사','prefix3_ce':'CE 학생','prefix3_kd':'KD 학생'}
ARMS=[('mix3',1000),('mix3',4000),('mix3',16000),('recent',4000)]


def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def main():
    scores = read(HERE/'scores.csv')
    contrasts = read(HERE/'contrasts.csv')
    classes = read(HERE/'service_scores.csv')
    ledger = json.loads((HERE/'data/manifest.json').read_text())
    def select(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    def f(rows,key='macro_f1'):
        assert len(rows)==2
        return np.mean([float(r[key])*100 for r in rows])
    def trio(rows):
        order=sorted(rows,key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in order]==SEEDS
        return (f(rows),*[float(r['macro_f1'])*100 for r in order])
    def vals(arm,budget,method,month,origin=202502,mode='common_strict'):
        return select(scores,arm=arm,budget=budget,method=method,target=month,origin=origin,mode=mode)
    out=['# 혼합20 라벨 예산과 시간 전이 실험 결과','',
         '같은 20종에 대해 2024년 12월 말, 2025년 1월 말, 2월 말까지 확보한 자료로 각각 학습했다. 과제에 맞춰 미리 학습한 가중치를 넘겨주지 않고, 공개 2022년 가중치에서 시작했다. 다음 달부터 평가하며 4·5월은 같은 원본 평가셋도 전수 채점했다. 총 24개 조건에서 교사 24개, 같은 구조의 CE 학생 24개와 KD 학생 24개를 학습했다. 이하 본문의 점수는 100점 척도이고 차이는 %p다.','',
         '## 2월까지 학습한 모델을 기존 4·5월 공통 시험에 적용','',
         '표는 엄격 공통 마스크에서 일반 Macro-F1 두 시드 평균이며 괄호는 시드 701 / 702다. 4월 375,525건, 5월 361,812건에서 모든 표의 행을 동일하게 채점했다.','',
         '|학습자료|모델|4월|5월|5월−4월|','|---|---|---:|---:|---:|']
    for arm,b in ARMS:
        title=('최근 1개월' if arm=='recent' else '최근 3개월')+f' {b:,}'
        for m in METHODS:
            a=trio(vals(arm,b,m,202504));v=trio(vals(arm,b,m,202505))
            out += [f'|{title}|{MNAME[m]}|{a[0]:.2f} ({a[1]:.2f} / {a[2]:.2f})|{v[0]:.2f} ({v[1]:.2f} / {v[2]:.2f})|{v[0]-a[0]:+.2f}|']
    out+=['','서비스별 빈도를 먼저 1/20씩 맞춘 균등 Macro-F1(두 시드 평균)도 같은 모델에서 확인했다. 희소 서비스까지 동일한 출현 비중으로 계산하므로 일반 Macro-F1과 값이 다를 수 있다.','',
          '|학습자료|교사 4월 / 5월|CE 학생 4월 / 5월|KD 학생 4월 / 5월|','|---|---:|---:|---:|']
    for arm,b in ARMS:
        row=[('최근 1개월' if arm=='recent' else '최근 3개월')+f' {b:,}']
        for method in METHODS:
            pair=[f(vals(arm,b,method,t),'uniform_macro_f1') for t in (202504,202505)]
            row.append(f'{pair[0]:.2f} / {pair[1]:.2f}')
        out+=['|'+'|'.join(row)+'|']
    out+=['','## 동일한 4천 건에서 바뀐 것','',
        '|비교(앞 조건−뒤 조건)|4월|5월|','|---|---:|---:|']
    for m in METHODS:
        diff=[f(vals('mix3',4000,m,i))-f(vals('recent',4000,m,i)) for i in [202504,202505]]
        out+=[f'|{MNAME[m]}, 3개월 고르게 추출−최근 1개월|{diff[0]:+.2f}|{diff[1]:+.2f}|']
    for arm in ['mix3','recent']:
        for l,r in [('prefix3_kd','prefix3_ce'),('prefix3_kd','linear')]:
            diff=[f(vals(arm,4000,l,i))-f(vals(arm,4000,r,i)) for i in [202504,202505]]
            out+=[f'|{arm}, {MNAME[l]}−{MNAME[r]}|{diff[0]:+.2f}|{diff[1]:+.2f}|']
    out+=['','## 학습 시점과 시험 월을 분리한 4천 건 비교','',
          '아래 표의 첫 패널은 서비스당 최대 1,500건(모든 월 총 135,645건)을 평가하고 실제 클래스 빈도로 역가중한 일반 Macro-F1 두 시드 평균이다. 3개월 4천 건으로 학습했다. 같은 열을 아래로 보면 같은 미래 월과 동일 문항에서 학습 시점의 차이를 볼 수 있다. 같은 행 안의 월별 차이는 수집한 트래픽·요일·서비스 구성 변화도 포함한다.','',
          '|기준일|모델|2025년 1월|2월|3월|4월|5월|','|---|---|---:|---:|---:|---:|---:|']
    for o in ORIGINS:
        for m in METHODS:
            row=[str(o),MNAME[m]]
            for i in [202501,202502,202503,202504,202505]:
                v=vals('mix3',4000,m,i,o,'query')
                row.append(f'{f(v):.2f} (+{MONTHS.index(i)-MONTHS.index(o)}개월)' if v else '—')
            out+=['|'+'|'.join(row)+'|']
    out+=['','4월·5월 엄격 전수와 달리 위 표의 4월·5월은 해당 UTC 월의 추정치다. 기존 공통 시험행과 원천 월 전체의 모집단 정의가 다르므로 표끼리 절대 수치를 짝지어 뺄 수 없다.','',
      '## 16,000건으로 늘린 효과와 KD 효과의 불확실성','',
      '아래는 2월 기준 자료와 3월(+1), 4월(+2), 5월(+3)의 UTC 층화 표본이다. 각 칸은 평균 차이 [날짜 짝지은 95% 구간]이며 시드별 부호는 원시 대조표에 있다. 같은 시험월의 UTC 날짜를 두 모델과 두 시드에 함께 재추출해 500회 계산했다. 두 시드는 고정되어 있다. 다중비교 보정 및 새 사이트의 불확실성을 나타내는 구간은 따로 추정하지 않았다.','',
      '|비교|3월|4월|5월|','|---|---:|---:|---:|']
    for con,m,b in [('labels_16k_minus_4k',m,16000) for m in METHODS]+[('kd_minus_ce','prefix3_kd',b) for b in (1000,4000,16000)]:
        row=[f'{MNAME[m]} 16k−4k' if con.startswith('labels') else f'{b:,}건 KD−CE']
        for month in (202503,202504,202505):
            sel=select(contrasts,mode='query',origin=202502,arm='mix3',method=m,budget=b,contrast=con,metric='macro_f1',target=month)
            assert len(sel)==1
            q=sel[0];row+=[f"{float(q['mean_pp']):+.2f} [{float(q['paired_day_q025_pp']):+.2f}, {float(q['paired_day_q975_pp']):+.2f}]"]
        out+=['|'+'|'.join(row)+'|']
    out+=['','## 2월 기준 3개월 16,000건 학습에서 서비스별 5월 변화','',
          '같은 서비스의 4월·5월 일반 F1 차이다. F1 변화에는 정밀도와 재현율 변화, 기타 서비스에서 유입된 오탐 변화가 함께 반영된다. 세 가지 방법·두 시드의 모든 P/R/F1은 service_scores.csv에 있다.','',
          '|서비스|교사 4월→5월 변화|CE 학생 변화|KD 학생 변화|','|---|---:|---:|---:|']
    for svc in cohorts()['classes']:
        row=[svc]
        for m in METHODS:
            sel=select(classes,mode='common_strict',origin=202502,arm='mix3',budget=16000,method=m,service=svc)
            delta=f(select(sel,target=202505),'f1')-f(select(sel,target=202504),'f1')
            row+=[f'{delta:+.2f}']
        out+=['|'+'|'.join(row)+'|']
    out+=['','## 실제로 사용한 라벨과 해석','',
        '|학습 컷오프|직전 3개월 정답을 확인한 후보 행|동일 입력의 라벨이 충돌한 행|같은 라벨 중복 추가 행|층화 후 적합 라벨|시험으로 모델 선택한 행|',
        '|---|---:|---:|---:|---:|---:|']
    for o in ORIGINS:
        r=next(r for r in ledger['fit_ledger'] if r['origin']==o)
        out += [f"|{o}|{r['labels_in_three_month_pool']:,}|{r['conflicting_rows']:,}|{r['same_label_extra_rows']:,}|1,000 / 4,000 / 16,000|0|"]
    out+=['','층화 실험은 과제 라벨로 전체 후보를 정제하고 서비스별 개수를 맞춘 뒤 위 개수만 적합한다. 라벨을 이 개수만 구매해도 같은 결과가 난다는 주장은 별도 구매 대조에 의존한다. 공개 W46 사전학습에 들어간 원 연구의 라벨·비용은 이 예산 밖에 있다. 한 시드의 후보군에서 1k ⊂ 4k ⊂ 16k를 확인했다. CE/KD 학생은 공개 체크포인트·초기화·최적화·1,200회×96 샘플 순서·증강이 같으며 구매한 동일 20종 표 안에서 진행한 조건이다. 1,000개 학습은 16,000개 학습보다 각 행을 더 많이 반복해서 본다.',
      '','교사 입력은 30패킷 고정 W46 인코더의 L2 정규화 448차원 표현이다. 학생은 W46 앞 3개 블록과 신규 학습 출력기로 전체 443,528개 파라미터를 미세조정한다. CE/KD 차이는 손실만 바꾼 인과 대조이고 교사−학생 차이는 구조·최적화 차이까지 포함한다. 이 자료만으로 다른 기관에서의 성능이나 5배 배포 속도를 주장할 수 없다.',
      '','이 평가의 4·5월은 과거 프로젝트가 이미 반복해서 살펴본 시기다. 기준일 이후의 과제 학습 자료·검증 선택·미래 체크포인트를 이번 학습에 쓰지 않은 역사적 재분석으로 해석한다. 원 데이터셋의 누락 수집일이 있고, 3개 cutoff와 두 시드·중첩 예산은 서로 독립적인 연구가 아니다. 같은 입력 PPI와 ID 중복을 배제했어도 익명화된 사용자·세션·서버까지 분리한 근거는 확보하지 못했다.',
      '','**검산 파일** 72개 잠금 모델의 SHA는 freeze.json, 표 전체는 scores.csv, 서비스별은 service_scores.csv, 같은 행의 조건 간 차이는 contrasts.csv, 정수 혼동행렬은 confusions.npz, 훈련·쿼리 표본과 라벨 명세는 data/manifest.json에 기록했다. 4·5월 기존 전체(common_all), 엄격 제외(common_strict), 실제 UTC월 층화층(query) 세 모드를 구별해야 한다.','']
    total=sum(r['sample'] for r in ledger['monthly_query_ledger'])
    out=[s.replace('135,645건',f'{total:,}건') for s in out]
    if all((HERE / q).exists() for q in ['paid_labels/verification.json','paid_labels/five_seed_4k/verification.json','month_swap/verification.json','weight_audit.json']):
        out+=['','## 실제 라벨 획득·월 교체 후속 검증','',
              '실제 16,000개 무작위 라벨 구매에서 두 시드 평균 5월 KD 일반 Macro-F1은 65.98로, 미리 서비스별 균형을 맞춘 적합 16k의 66.76에 가까웠다. 같은 두 조건의 균등 Macro-F1은 64.46과 77.70이다. 1k 구매에서는 Drive·Docs·Translate 중 일부를 한 건도 얻지 못했고, 4k 구매에서도 일부 서비스는 1~4건만 확보했다. [1k·4k·16k 두 시드와 실제 라벨 원장](paid_labels/RESULTS.md)',
              '','실제 4k를 다섯 시드로 반복했을 때 5월 일반 Macro-F1은 무작위 구매 교사 57.98, CE 59.17, KD 58.56이었다. 64군집 균등 구매는 순서대로 57.35, 57.88, 57.45였고 각 방법에서 다섯 시드 중 하나에서만 양의 차이를 보였다. Docs와 SafeBrowsing의 KD 서비스 F1은 개선됐지만 Translate·Authentication·Google-www에서는 더 많이 하락했다. [5개 시드·20종의 획득량과 서비스별 결과](paid_labels/five_seed_4k/RESULTS.md)',
              '','시간 효과는 두 시드 모두 4,000개 중 2,667개 행과 위치를 고정한 대조로 다시 검사했다. 남은 1,333개를 같은 11월에서 새로 뽑는 대신 2월에서 뽑으면 5월 일반 Macro-F1이 교사 +6.27, CE +6.00, KD +5.44%p였다. 같은 달에서 표본만 다시 뽑았을 때는 최초 대비 +0.57, −0.20, −0.07%p였다. 3·4월에서도 두 시드와 세 모델의 향상 방향이 같았다. 처음 관찰한 시간차를 설명하기 위한 사후 검사다. [고정 행·짝지은 신뢰구간·서비스별 차이](month_swap/RESULTS.md)',
              '','주 실험의 48개 학생 가중치를 각각 공개 초기화와 직접 비교했다. 학생당 443,528개 스칼라 중 440,107~441,318개가 달라졌고, 전혀 달라지지 않은 파라미터 텐서는 없었다. BatchNorm 실행 통계 등 1,728조는 모두 원래 값과 같았다. 가중치가 움직인 양과 개별 가중치의 인과 기여는 다른 질문이다. [계층별 가중치 변화](weight_movements.csv) · [실행 명령과 자료 해석](RUN.md)','']
    (HERE/'RESULTS.md').write_text('\n'.join(out))
    print('Wrote RESULTS.md')


if __name__=='__main__':main()
