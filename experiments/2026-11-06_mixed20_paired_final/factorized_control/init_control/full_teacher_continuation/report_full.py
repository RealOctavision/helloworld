"""Write full- and compact-capacity continuation results with both KPI denominators."""
from collections import defaultdict
import csv,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
CE=HERE.parent/'long_ce'
SETS=(('school_full','202504'),('school_full','202505'),('S_May','202505'))
NAMES={'M2':'원래 M2 교사','M2_KD_50':'추가 학습한 전체 M2','I_KD_50':'계승 저랭크 학생·CE+KD','I_CE_50':'계승 저랭크 학생·CE만'}


def rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def make():
    v=json.loads((HERE/'evaluation_verified.json').read_text());assert v['archived_new_predictions']==30
    summary={(r['split'],r['month'],r['arm']):r for r in rows(HERE/'summary.csv')}
    effects={(r['split'],r['month'],r['term']):r for r in rows(HERE/'contrasts.csv') if r['metric']=='natural_f1'}
    kpis=defaultdict(list)
    for r in rows(HERE/'kpi.csv'):kpis[r['split'],r['month'],r['teacher'],r['student']].append(r)
    lines=['# 전체 교사에도 같은 후속 학습을 적용한 비교','','압축 학생에만 학습 기회를 더 주었을 때 생기는 차이를 확인하기 위해, 원래 시드별 M2 자체를 복원해 동일한 1월 4,000건과 원 M2의 고정 소프트 타깃으로 50 epoch 더 학습했다. 같은 입력·시드·50 epoch·학습률 0.003·워밍업 5 epoch·2월 체크포인트 선택·T=2 증류 조건을 사용했다. 정규화 통계와 dropout은 고정하고 학습 가능한 아핀 가중치 등은 업데이트했다.','', '전체 교사는 원래 M2를, 압축 학생은 저랭크 근사와 교사 내부 출력 보정을 거친 D0를 출발점으로 사용한다. 이 비교는 전체 모델과 학생에 같은 후속 학습 기회를 주었을 때 두 방법의 결과를 잰다. 구조·초기 보정 중 어느 쪽이 얼마를 설명하는지는 분리하지 않았다.',
        '', '### 평균 일반 Macro-F1 (%)','','|모델|학교 전체 4월|학교 전체 5월|추가 5월 S (IPW)|','|---|---:|---:|---:|']
    for a,n in NAMES.items():
        lines.append(f"|{n}|"+'|'.join(f"{float(summary[k+(a,)]['natural_f1_mean_pct']):.3f}" for k in SETS)+'|')
    lines+=['','### 동일 시드 간 차이 (%p)','','|앞 조건 − 뒤 조건|학교 4월 [95%]·양수 시드|학교 5월 [95%]·양수 시드|추가 5월 S [95%]·양수 시드|','|---|---:|---:|---:|']
    for a,b in [('M2_KD_50','M2'),('M2','I_KD_50'),('M2_KD_50','I_KD_50'),('I_KD_50','I_CE_50')]:
        cs=[]
        for k in SETS:
            r=effects[k+(f'{a} minus {b}',)]
            cs.append(f"{float(r['mean_pp']):+.3f} [{float(r['crossed_low']):+.2f}, {float(r['crossed_high']):+.2f}] · {r['positive_seeds']}/5")
        lines.append(f"|{NAMES[a]} − {NAMES[b]}|"+'|'.join(cs)+'|')
    lines+=['','### 교사 기준에 따라 달라지는 2%p·5배 동시 판정','','|기준 교사|학생|학교 4월|학교 5월|추가 5월 S|','|---|---|---:|---:|---:|']
    for t in ('M2','M2_KD_50'):
        for a in ('I_KD_50','I_CE_50'):
            hits=[sum(r['joint_pass']=='True' for r in kpis[k+(t,a)]) for k in SETS]
            lines.append(f"|{NAMES[t]}|{NAMES[a]}|"+'|'.join(f"{v}/5" for v in hits)+'|')
    lines+=['','학교의 최초 기준 교사는 원래 M2이고 지정 평가는 4월이었다. 추가 학습한 M2를 기준으로 하는 격차도 별도로 보였다. 두 교사는 같은 695,593개 파라미터다. 개별 학생의 정확한 배수와 시드별 격차는 kpi.csv에 있다. 5월 S는 같은 CESNET 망·월의 별도 표집이다. 날짜와 다섯 시드를 짝지은 2,000회 교차 재표집 범위는 이 비교의 불확실성이다. 외부 네트워크의 예측구간은 측정하지 않았다.','','### 2월 체크포인트 선택','',
        '|모델|201|202|203|204|205|','|---|---:|---:|---:|---:|---:|']
    for a,p in [('M2_KD_50',HERE),('I_CE_50',CE),('I_KD_50',HERE.parent)]:
        states=json.loads((p/'training_lock.json').read_text())['outputs']
        ep=[(states[str(s)][a] if a=='I_KD_50' else states[str(s)])['epoch'] for s in range(201,206)]
        lines.append(f'|{NAMES[a]}|'+ '|'.join(map(str,ep))+'|')
    lines+=['','per_seed.csv와 paired_seeds.csv에 전체·공통·추가 S의 일반 F1·서비스균등 F1·정확도와 대응 차이가 있다. evaluation_verified.json에 검증과 각 출력 해시가 있다. training_lock.json은 평가 전에 고정된 시드별 선택 목록이다. 전체 교사 및 별도 긴 CE 학습 각각을 완료해 두 training_lock.json이 생성된 다음, 같은 학습 환경에서 assess_full.py infer, assess_full.py summarize, report_full.py를 실행한다. 이 추가 실험에서 본 평가월은 이전과 겹친다.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    short=['# 50 epoch를 동일하게 적용한 학생에서 CE와 증류 비교','',
        '시드마다 같은 D0 계승 가중치, 학습행·배치·학습률·일정에서 정답 학습 CE와 CE+KD만 바꿨다. KD는 T=2, 알파 0.5이며 원래 M2의 로짓을 사용했다. 양쪽 모두 교사 가중치를 계승해 출발한다. 전체 모델·교사 기준은 ../full_teacher_continuation/RESULTS.md에 있다.',
        '', '|평가|CE 단독 F1|CE+KD F1|KD−CE %p [95%]·양수 시드|','|---|---:|---:|---:|']
    for label,k in zip(['학교 4월','학교 5월','추가 5월 S'],SETS):
        r=effects[k+('I_KD_50 minus I_CE_50',)];a=float(summary[k+('I_CE_50',)]['natural_f1_mean_pct']);b=float(summary[k+('I_KD_50',)]['natural_f1_mean_pct'])
        short.append(f"|{label}|{a:.3f}|{b:.3f}|{float(r['mean_pp']):+.3f} [{float(r['crossed_low']):+.2f}, {float(r['crossed_high']):+.2f}] · {r['positive_seeds']}/5|")
    (CE/'RESULTS.md').write_text('\n'.join(short)+'\n')
if __name__=='__main__':make()
