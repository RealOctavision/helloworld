"""Write the Korean readout and a cross-replication effect table for the exact-budget comparison."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
LABELS={'M2':'원래 M2 교사','strict':'같은 4천 개선 교사','B_oldKD':'B 학생 · M2의 자기포함 표적',
        'B_strictKD':'B 학생 · 개선 교사의 자기제외·교차적합 표적','B_strictInKD':'B 학생 · 개선 교사의 자기포함 표적'}
MONTHS=('202504','202505')


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    aggregated={(r['month'],r['arm']):r for r in rows(HERE/'summary.csv')}
    deltas=rows(HERE/'effects.csv'); kpi=rows(HERE/'school_kpi.csv')
    oldw=rows(HERE.parent/'strict/paired_scores.csv')
    prior={}
    for r in oldw:
        if r['population']=='full':
            for name,field in (('strict','strict_natural'),('M2','m2_natural')):
                prior[r['month'],name,int(r['seed'])]=100*float(r[field])
    for r in rows(HERE.parent/'target_generation_control/per_seed.csv'):
        if r['source'] in MONTHS:
            prior[r['source'],r['arm'],int(r['seed'])]=float(r['natural_f1'])
    out=['# 같은 4천 건에서 교사를 바꾸면 학생도 좋아지는가', '',
         '새 시드 206–210마다 혼합20의 1월 정제 흐름을 서비스당 200건, 총 4,000건 사용했다. 원래 M2와 같은 공개 2022년 인코더에서 출발해 새 교사를 시드마다 별도로 맞췄다. 개선 교사는 입력의 처음 30패킷을 448차원 벡터로 표현하고, 가장 가까운 8개 흐름의 답에 75%, 로지스틱 분류기의 답에 25%를 줬다. 다월 학습 데이터를 추가하지 않았다.', '',
         '모든 B 학생은 구조·초기 가중치·훈련행·미니배치 순서·50 epoch·1,600 업데이트·2월 선택 기준이 같다. 정답과 교사 확률을 1:1로 사용했고 증류 온도는 1이다. ① M2가 자신의 학습행에 준 답, ② 개선 교사가 자기 이웃을 제외하고 해당 행을 보지 않은 선형 분류기로 낸 답, ③ 개선 교사가 4천 전체를 조회해 낸 답을 비교했다. ②에서는 이웃의 자기 행 제외와 선형 분류기의 5분할 교차적합이 함께 달라진다.', '',
         '## 같은 공식 4월 379,194건과 5월 365,258건', '',
         '셀은 4월 / 5월 5시드 평균(%)이다. 일반 Macro-F1은 실제 서비스 빈도의 혼동행렬에서 클래스별 F1을 평균한다. 서비스 균등 F1은 먼저 참 서비스 빈도를 균등하게 놓고 같은 계산을 한다.', '',
         '| 모델·교사가 만든 1월 표적 | 일반 Macro-F1 | 서비스 균등 F1 | 정확도 |','|---|---:|---:|---:|']
    for a,label in LABELS.items():
        vals=[' / '.join(f"{float(aggregated[tag,a][key]):.2f}" for tag in MONTHS) for key in ('natural_f1','uniform_f1','accuracy')]
        out.append('| '+label+' | '+' | '.join(vals)+' |')
    out+=['','## 교사의 개선과 학생에게 전달된 차이', '',
          '각 행은 왼쪽 모델에서 오른쪽 모델을 뺀 일반 Macro-F1 차이(%p)다. Δ와 5개 중 양수 개수를 분리해, 원래 201–205와 새 206–210에서 방향이 유지되었는지 확인한다. 새 구간은 해당 월의 날짜와 모델 시드를 짝지어 2,000회 재표집한 95% 민감도 구간이다.', '',
          '| 월 | 비교 | 201–205 Δ, 양수 시드 | 206–210 Δ, 양수 시드 | 새 시드×날짜 95% 구간 |','|---|---|---:|---:|---:|']
    contrast={('strict','M2'):'개선 교사 − M2 교사',('B_strictKD','B_oldKD'):'자기제외 개선 표적 학생 − M2 표적 학생',
              ('B_strictInKD','B_oldKD'):'자기포함 개선 표적 학생 − M2 표적 학생',('B_strictKD','B_strictInKD'):'개선 교사의 자기제외 − 자기포함 학생'}
    series=[]
    for record in deltas:
        if record['metric']!='natural_f1':continue
        tag,l,r=record['month'],record['arm'],record['reference']
        diff=[prior[tag,l,s]-prior[tag,r,s] for s in range(201,206)]
        od=mean(diff);op=sum(v>0 for v in diff);nd=float(record['difference_pp']);nn=int(record['positive_seeds']);low=float(record['seed_date_low']);high=float(record['seed_date_high'])
        series.append(dict(month=tag,arm=l,reference=r,old_201_205_delta_pp=od,old_positive=op,new_206_210_delta_pp=nd,new_positive=nn,
                           new_seed_day_95_low=low,new_seed_day_95_high=high,new_seed_deltas=record['seed_deltas']))
        out.append(f"| {int(tag[-2:])}월 | {contrast[l,r]} | {od:+.2f}, {op}/5 | {nd:+.2f}, {nn}/5 | [{low:+.2f}, {high:+.2f}] |")
    with (HERE/'replication_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=series[0]);w.writeheader();w.writerows(series)
    out+=['','## 원래 목표와 해석','',
          '학교의 크기 목표는 B 학생 49,308개 대 원래 M2 695,593개로 14.11배다. 그와 동시에 일반 Macro-F1이 같은 시드 M2보다 최대 2%p만 낮아야 한다. 시드별로 계산한 평균 격차와 두 기준을 모두 만족한 시드 수는 아래와 같다.', '',
          '| 학생 | 4월 M2와 평균 격차 / 동시 달성 | 5월 M2와 평균 격차 / 동시 달성 |', '|---|---:|---:|']
    for a in ('B_oldKD','B_strictKD','B_strictInKD'):
        cells=[]
        for tag in MONTHS:
            group=[r for r in kpi if r['month']==tag and r['arm']==a];assert len(group)==5
            cells.append(f"{mean(float(v['M2_pp_gap']) for v in group):.2f}%p / {sum(v['meets_both']=='True' for v in group)}/5")
        out.append('| '+LABELS[a]+' | '+' | '.join(cells)+' |')
    locks=json.loads((HERE/'target_lock.json').read_text())['models']
    mass=[mean(v['targets'][arm]['true_mass_pct'] for v in locks.values()) for arm in ('B_strictKD','B_strictInKD')]
    out += ['', f'자기제외 표적은 1월 정답 클래스에 평균 {mass[0]:.2f}%를, 자기포함 표적은 {mass[1]:.2f}%를 배정했다. 자기포함 확률은 같은 라벨과 특징이 저장된 자신의 이웃을 조회할 수 있다. 참 클래스에 준 평균 확률은 표적 진단이며, 이것만으로 학생 성능차의 원인을 확정할 수는 없다.', '',
            '기존 4·5월을 다시 사용한 무작위 학습 표본·초기화 재현이다. 5개 시드는 같은 월 행을 공유하고 1월 표본도 부분적으로 겹친다. 신규군의 원래 M2는 기존 공개 교사를 같은 방식으로 로컬 CPU에서 다시 적합했다. 과거 201–205와의 절대 성능 차이를 순수한 시드 효과로 해석할 수 없다. 향후 월·기관의 독립 검증과 분리한다.', '',
            '[실험 전 동결 규약](PROTOCOL.md) · [가중치·표적 SHA](target_lock.json) · [10개 체크포인트의 2월 재생·기존 M2 표적 학생과 초기화/행순서 대조](student_lock.json) · [모델별·월별·시드별 원점수](per_seed.csv) · [모든 지표의 대비·민감도 구간](effects.csv) · [학교 KPI](school_kpi.csv)']
    (HERE/'RESULTS.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__': main()
