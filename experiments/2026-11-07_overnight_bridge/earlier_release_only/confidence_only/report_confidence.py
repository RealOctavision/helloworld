import csv
from pathlib import Path
import sys
import numpy as np
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent))
from w47_utils import load,sha

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def sel(r,**kw):
    return [v for v in r if all(v[k]==str(a) for k,a in kw.items())]
def pct(row,key):return 100*float(row[key])

def main():
    valid=load(C/'verification.json')
    for f,digest in valid['statistics'].items():assert sha(C/f)==digest
    allscores=read(C/'summary.csv');means=read(C/'two_seed_means.csv');top=read(C/'w47_top3_wrong.csv')
    role_names={'champion':'혼합20 교사','expanded_KD':'혼합20 KD 학생'}
    out=['# 확률 90% 이상으로 잘못 답한 혼합20 교사와 학생','',
       '2025년은 XS 5월의 기존 비노출 평가행, 2022년은 CESNET W47의 기존 양방향·비노출 혼합20 표본이다. 두 모델의 원래 20차원 확률 중 가장 큰 값이 **0.90 이상**이면 고확신이라고 정의했다. 실제 배포 교사와 학생의 두 시드(301·302)를 그대로 사용했다. 보정 효용은 클래스 확률이 아니므로 여기에 쓰지 않았다. 모든 열은 동결한 원판정에 대한 기술통계다.','',
       '학생은 오래된 자료에서 덜 자주 확신했지만 오류를 항상 알아차리지는 못했다. 서비스 균등 기준 W47에서 학생 출력의 67.59%가 0.90 미만이었고 전체 오답의 92.69%가 이 구간에 들었다. 반대로 고확신으로 남은 출력 중 9.68%는 실제 오답이었다. 같은 계산에서 2025년 5월의 고확신 오답률은 0.73%였다.','',
       '## 서비스당 1/20 비중으로 비교','',
       '두 시드 각각 참 서비스의 총 비중을 1/20로 맞춰 통계를 구한 뒤 두 결과를 평균했다. “고확신 중 오답률”은 그 서비스 균등 모집단에서 p≥0.90을 만족한 흐름만 조건부로 봤을 때의 오답률이다. “전체 오답 중 고확신”은 분모를 **모든 오답**으로 바꾼 값이다.','',
       '|자료|모델|전체 정확도|평균 p|고확신 비율|고확신 중 오답률|낮은 확신 중 오답률|전체 오답 중 고확신|','|---|---|---:|---:|---:|---:|---:|---:|']
    for tag,title in [('XS_May','2025년 5월'),('W47','2022 W47')]:
        for role,name in role_names.items():
            r,=sel(means,cohort=tag,model=role,distribution='equal_service')
            out+=['|'+'|'.join([title,name,*[f'{pct(r,k):.2f}%' for k in ['accuracy','mean_top1','high_conf_coverage','high_conf_error','low_conf_error','error_fraction_high_conf']]])+'|']
    out+=['','고확신 구간 안에서도 실제 정확도를 확인했다.','',
       '|자료|모델|그 구간의 평균 p|그 구간의 실제 정확도|차이 (p−정확도)|','|---|---|---:|---:|---:|']
    for tag,title in [('XS_May','2025년 5월'),('W47','2022 W47')]:
        for role,name in role_names.items():
            r,=sel(means,cohort=tag,model=role,distribution='equal_service')
            conf=pct(r,'mean_top1_high_conf');acc=100-pct(r,'high_conf_error')
            out+=[f'|{title}|{name}|{conf:.2f}%|{acc:.2f}%|{conf-acc:+.2f}%p|']
    out+=['','## 원래 표본 기준 실제 건수','',
       '이번에는 각 행을 같은 비중으로 센다. 서비스별 같은 비중으로 계산한 위 표와 달리 많이 포함된 서비스가 더 큰 영향을 준다. 2022 W47의 값을 전체 주간 자연 트래픽으로 환산하지 않았다.','',
       '|자료|모델·시드|전체 건수|전체 정확도 / 평균 p|고확신 건수 / 비율|그중 오답 건수 / 비율|전체 오답 중 고확신|','|---|---|---:|---:|---:|---:|---:|']
    for tag,title in [('XS_May','2025년 5월'),('W47','2022 W47')]:
        for role,name in role_names.items():
            for s in [301,302]:
                r,=sel(allscores,cohort=tag,model=role,seed=s,distribution='sample')
                out+=[f"|{title}|{name} {s}|{int(r['rows']):,}|{pct(r,'accuracy'):.2f}% / {pct(r,'mean_top1'):.2f}%|{int(r['high_conf_count']):,} / {pct(r,'high_conf_coverage'):.2f}%|{int(r['high_conf_wrong']):,} / {pct(r,'high_conf_error'):.2f}%|{pct(r,'error_fraction_high_conf'):.2f}%|"]
    out+=['','## W47 고확신 오답이 많이 몰린 실제 서비스','',
       '각 모델에서 고확신 오답의 절대 건수가 많은 참 서비스 세 개를 두 시드 평균으로 정렬했다. 한 서비스 행은 같은 흐름을 두 모델 적합 시드로 각각 채점한 결과다. 전체 표본 수는 그 서비스의 모든 정답 행이고, 시드 열의 분모는 그중 모델이 고확신을 표시한 건수다. 서비스 자체가 흔한 경우에도 표에서 높게 나타날 수 있다.','',
       '|모델|실제 서비스|전체 표본 수|시드 301 고확신 오답/고확신|시드 302 고확신 오답/고확신|','|---|---|---:|---:|---:|']
    for role,name in role_names.items():
        for i in [1,2,3]:
            r,z=sorted(sel(top,model=role,rank=i),key=lambda v:v['seed'])
            assert r['service']==z['service'] and r['rows']==z['rows']
            def cell(v):return f"{int(v['high_conf_wrong']):,}/{int(v['high_conf_count']):,} ({pct(v,'high_conf_error'):.1f}%)"
            out+=[f"|{name}|{r['service']}|{int(r['rows']):,}|{cell(r)}|{cell(z)}|"]
    out+=['','## 검증과 해석 범위','',
       '점수 0.90은 분석 전에 한 번만 고정했으며 더 좋은 경계값을 찾지 않았다. W47에서는 양 모델의 모든 원확률을 현 배포 파일로 다시 재생했다. XS 5월 학생도 재생했다. XS 5월 교사는 기존 동결 champion의 전체 확률을 확인하고, 무작위 768행씩을 배포 ZIP로 재생해 20개 확률 자체를 대조했다. 8개 모델-시드-자료 조합의 모든 행에서 ID, 원 argmax, 유한값·비음성, 20개 확률 합을 검증했다. 동일 모델의 원 판정이 달라진 행은 0개였다. W47 표본 accuracy는 앞선 W47 표와 일치했다.',
       '','W47은 같은 CESNET 망의 2022년 과거 표본이며 사전학습 W46 직후다. W47 적격 자연 모집단 비중은 미상이고, 양 연도가 같은 서비스 비중이 되더라도 서비스 내부 구성은 다를 수 있다. 고확신 여부와 오류를 기술하는 이 결과는 새 기관에서 보편적으로 통하는 연도 감지기·최적 거부 기준·재보정 실험으로 확대할 수 없다. 이번 실험은 혼합20의 실제 교사와 학생에 한정했다.','',
       '재현 파일은 PROTOCOL.md와 lock.json(데이터를 결합하기 전에 고정한 범위), probability_receipt.json(전체 행 argmax 및 확률 검사), summary.csv(시드별 실제 건수와 가중 비율), two_seed_means.csv, services.csv(20종 전체), w47_top3_wrong.csv(원 분모가 있는 서비스 순위), verification.json에 있다.','']
    (C/'RESULTS.md').write_text('\n'.join(out))
    print('Confidence diagnostic reported.')

if __name__=='__main__':main()
