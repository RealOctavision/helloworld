"""Populate human-readable teacher tables from frozen scores (no selection)."""
from pathlib import Path
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent
SPLITS=('202504','202505','MayS')
NAMES=('학교 4월','학교 5월','같은 망 5월 S')
CELLS={'jan4000':'1월 4천','mar4000':'3월 4천','q14000':'1~3월 4천','jan16000':'1월 1만6천','q116000':'1~3월 1만6천'}
MODES={'single':'TCNET 단일','global_raw':'양 인코더 전역+원 패킷 MLP','global_raw_temporal':'양 전역+원 패킷+중간표현 MLP'}


def table(file):
    with (HERE/file).open() as f:return list(csv.DictReader(f))


def select(data,**keys):
    return [r for r in data if all(r[k]==v for k,v in keys.items())]


def avg(data,k):return float(np.mean([float(r[k]) for r in data]))


def p2(data):return f"{100*avg(data,'natural'):.2f} / {100*avg(data,'uniform'):.2f}"


def before_after(data,k,first='baseline',second='champion'):
    return f"{100*avg(select(data,model=first),k):.2f}→{100*avg(select(data,model=second),k):.2f}"


def main():
    import time
    required=('analysis/matrix_receipt.json','analysis/extended_receipt.json','analysis/retrieval_receipt.json','analysis/service_receipt.json','analysis/weight_receipt.json','historical/receipt.json')
    while not all((HERE/path).exists() for path in required):time.sleep(15)
    a=table('analysis/matrix_point.csv'); d=table('analysis/matrix_paired.csv')
    strong=table('analysis/extended_point.csv');sd=table('analysis/extended_paired.csv')
    knn=table('analysis/retrieval_point.csv'); ex=table('extended/external.csv');hist=table('historical/per_seed.csv')
    per=table('analysis/production_per_service.csv')
    text=[]
    def h(s):text.extend(['',s,''])
    def header(*names):text.extend(['| '+' | '.join(names)+' |','|'+'---|'*len(names)])
    def row(*vals):text.append('| '+' | '.join(map(str,vals))+' |')
    h('# 혼합20 교사 실험')
    text.append('학습 자료의 시기·양·중간표현을 나눈 통제 실험은 5개 학습 시드다. 최고 다월 교사의 변경은 별도로 시드 301·302에서 검증했다. 각 표의 평균은 시드마다 점수를 구한 뒤 계산했다.')
    school=[]
    for sp in SPLITS:
        subset=select(a,scope='full',split=sp,model='single')
        q=100*avg(select(subset,cell='q14000'),'natural')
        jan=100*avg(select(subset,cell='jan4000'),'natural')
        mar=100*avg(select(subset,cell='mar4000'),'natural')
        school.append((q-jan,mar-q))
    text.append('같은 4,000건·같은 업데이트 조건에서 1월만 쓴 단일 교사를 1~3월 혼합으로 바꾸면 학교 4월·5월·별도 5월 S 일반 F1이 각각 '+', '.join(f'{j:+.2f}' for j,k in school)+'%p 변했다. 같은 4천 적합행을 3월 한 달에 집중하면 혼합 4천 대비 각각 '+', '.join(f'{k:+.2f}' for j,k in school)+'%p였다. 이 결과에서는 최근 흐름을 학습에 넣은 점이 중요하며, 여러 달을 섞는 것 자체가 항상 유리하다는 설명은 성립하지 않는다.')
    h('## 기존 최고 교사와 추가 Q1 지원을 쓴 교사')
    text.append('기존 다월 교사를 동결하고 이미 계산하는 2,134차원 위에 MLP 하나를 더 학습했다. 각 시드에서 원 135,421행을 모두 포함해 총 428,712행으로 확대했다. 추가 MLP는 원/확대 지원 모두 같은 층과 초기화·달별/서비스별 미니배치 비중을 쓴다. 최종 모델은 원 교사 75% + 1,600회 학습한 확대 MLP 25%다. 선택은 후기 3월 87,145건을 두 시간대로 나눠 두 시드 모두 원 일반 F1 이상, 균등 F1 하락 0.30%p 이내를 요구했다. 3월 일반 F1 최저 +0.63%p, 평균 +0.72%p, 균등 F1 최저 −0.29%p였다.')
    h('**원 교사→선택 교사.** 학교 4월 376,282행, 5월 362,336행, 같은 망에서 별도 추출한 5월 S는 65,270행(역포함 가중 분모 634,288)이다.')
    header('평가','일반 F1 %','서비스 균등 F1 %','정확도 %','일반 변화 301/302 (%p)','일자 대응 95% 구간 (%p)')
    for sp,name in zip(SPLITS,NAMES):
        z=select(strong,scope='full',split=sp);pt=select(sd,scope='full',split=sp,contrast='champion_minus_baseline',metric='natural')[0]
        row(name,*[before_after(z,k) for k in ('natural','uniform','accuracy')],'/'.join(f'{float(v):+.2f}' for v in pt['per_seed_pp'].split()),f"[{float(pt['day_lo']):+.2f}, {float(pt['day_hi']):+.2f}]")
    h('**동일한 1,600회·배치 384·원 교사 50% 혼합으로 지원 라벨만 135,421→428,712로 늘린 효과.** 최종 모델의 전체 증가분과 분리한다.')
    header('평가','일반 변화 (%p)','균등 변화 (%p)','일반 변화 301/302 (%p)')
    for sp,name in zip(SPLITS,NAMES):
        z=select(sd,scope='full',split=sp,contrast='matched_expanded_minus_matched_original')
        nn=select(z,metric='natural')[0];uu=select(z,metric='uniform')[0]
        row(name,f"{float(nn['mean_pp']):+.2f}",f"{float(uu['mean_pp']):+.2f}",'/'.join(f'{float(v):+.2f}' for v in nn['per_seed_pp'].split()))
    text.append('데이터 효과 대조로 사전에 50%로 고정한 확대 head의 절대 일반/균등 F1은 4월 80.02/88.40%, 5월 78.68/87.02%, S 79.16/87.27%다. 4월 일반 수치는 더 높고 균등 F1은 구 교사보다 낮다. 이 수치로 3월에 동결한 25% 혼합을 사후 교체하지 않았다.')
    h('**다른 최고 교사 후보.** 공개+Q1 전역표현을 64차원으로 줄이고 훈련 행의 256개 중심 중 가까운 4곳에서 이웃을 검색했다. 3월 적격인 이웃 비중 20%는 16개 이웃을 쓴다. 아래 60%는 개발 균등 F1 제한을 넘긴 사전 진단용 후보로 고정했다. 표는 일반/균등 F1(%)이다.')
    header('후보',*NAMES)
    for mode,title in [('baseline','기존 다월'),('selected','이웃 20%'),('diagnostic','이웃 60% 진단')]:
        row(title,*[p2(select(knn,scope='full',split=sp,model=mode)) for sp in SPLITS])
    h('## 자료량, 수집 월, 중간층')
    text.append('모든 조합을 같은 공개 2022 W46에서 시작해 TCNET 뒷부분 1,400회, 선택된 모델에서 전체 800회까지 미세조정했다. 배치 96이다. 서비스당 200/800건, 각 시드의 같은 시기 4천은 1만6천에 포함된다. Q1은 1·2·3월을 같은 수에 가깝게 뽑는다. 3월 단독 4천은 혼합 4천의 3월 1,320행을 포함한다. 3월만으로 800개를 확보하기 어려운 서비스가 있어 3월 단독 1만6천은 구성하지 않았다. 301·302는 각 원 은행, 303·304·305는 301의 원 은행에서 각각 별도 서브셋과 초기화를 써 새로 적합했다.')
    text.append('단일·추가 MLP 모두 같은 후기 3월 두 구간에서 모델을 선택했다. MLP 둘은 같은 2,134→256→128→20 층, 1,200회×384배치와 75% MLP + 25% 단일 확률을 쓴다. 중간 위치 좌표를 0으로 가리거나 실제 값을 열어준 부분이 둘의 차이다. 일반/서비스 균등 F1(%)이다.')
    header('적합 자료','출력',*NAMES)
    for tag,title in CELLS.items():
        for mode,label in MODES.items():
            row(title,label,*[p2(select(a,scope='full',split=sp,cell=tag,model=mode)) for sp in SPLITS])
    h('**같은 시드 안에서 뺀 일반 F1 차이.** %p와 증가한 시드 수를 쓴다. 다른 출력·시드마다의 값, 날짜 재표집 구간은 [전체 대응 차이](analysis/matrix_paired.csv)에 있다.')
    header('비교',*NAMES)
    pairs=[('Jan_to_Q1_4000','single','단일 · 1월 4천→Q1 4천'),('Jan_to_Mar_4000','single','단일 · 1월 4천→3월 4천'),('Mar_to_Q1_4000','single','단일 · 3월 4천→Q1 4천'),('4k_to_16k_jan','single','단일 · 1월 4천→1만6천'),('4k_to_16k_q1','single','단일 · Q1 4천→1만6천'),('time_by_amount_interaction','single','단일 · Q1 자료량 효과−1월 자료량 효과')]
    pairs.extend(('add_intermediate_taps',k,v+' · 중간표현 추가') for k,v in CELLS.items())
    for contrast,cond,name in pairs:
        vals=[]
        for sp in SPLITS:
            z=select(d,scope='full',split=sp,metric='natural',contrast=contrast,condition=cond)[0]
            vals.append(f"{float(z['mean_pp']):+.2f} ({z['positive_seeds']}/5)")
        row(name,*vals)
    h('**모델군 동결 뒤 확인한 4월 S.** 같은 망의 별도 표본 82,375흐름(가중 656,283)에서 단일 TCNET 일반 F1은 1월 4천 58.67%, Q1 4천 67.85%, 1월 1만6천 62.19%, Q1 1만6천 72.82%였다. 같은 4천 1월→Q1 +9.19%p, 5/5(날짜 구간 +8.96~+9.42). Q1 자료량 4천→1만6천 +4.97%p, 5/5(+4.79~+5.14). Q1 1만6천에서 전역+원 패킷에 중간좌표만 추가한 변화는 +0.003%p, 3/5였다. 이 패널에는 원·추가 Q1 적합행 및 3월 검증행과 ID/정확 PPI 직접 일치가 없었다. [S4/S5의 120개 측정값](reuse/S_pair_points.csv) · [짝지은 비교와 구간](reuse/S_pair_effects.csv)')
    h('## 서비스별 변화와 중복')
    text.append('학교 5월에서 일반 F1 변화가 가장 큰 세 서비스와 가장 작은 세 서비스를 모두 같은 기준으로 골랐다. 원/새 모델별 전체 20종의 정밀도·재현율·F1·분모는 [전체 서비스 표](analysis/production_per_service.csv), 잘못 예측한 방향별 행 수는 [혼동 쌍](analysis/production_confusion_changes.csv)에 있다.')
    header('서비스','기존→새 F1 %','정밀도 변화 (%p)','재현율 변화 (%p)','추가 Q1 적합 행')
    z=select(per,scope='full',split='202505')
    labs=sorted({x['service'] for x in z},key=lambda k:avg(select(z,service=k),'f1_delta_pp'))
    for lab in labs[-3:][::-1]+labs[:3]:
        v=select(z,service=lab);row(lab,f"{100*avg(v,'f1_old'):.2f}→{100*avg(v,'f1_new'):.2f}",f"{avg(v,'precision_delta_pp'):+.2f}",f"{avg(v,'recall_delta_pp'):+.2f}",f"{avg(v,'extra_fit'):,.0f}")
    h('Translate·Drive·Docs는 원 Q1 은행에서 이미 가능한 해당 클래스 지원행을 모두 써 추가한 양성 학습행이 0개였다. 학교 5월 세 서비스의 정밀도는 각각 +1.62, +1.43, +1.35%p, 재현율은 −0.43, −0.40, −0.97%p다. 다른 트래픽에 해당 서비스 이름을 붙인 행이 줄었다. 예컨대 YouTube→Docs가 시드 평균 91.5건, Google WWW→Docs가 73.5건 감소했다. 추가된 어떤 개별 흐름이 이 변화를 일으켰는지는 이 표로 분리할 수 없다.')
    h('추가 Q1 지원·선택과 모든 연구 분기의 exact PPI/ID에 일치하는 행을 합쳐 제외한 민감도다. 공개 사전학습의 개별 흐름 노출, 사용자·기기·세션 간 연결성은 확인하지 못했다. [원천별 정확한 중복표](overlap/exact.csv)')
    header('평가','전체→공통 제외 후 행 수','원→새 일반 %','원→새 균등 %')
    for sp,name in zip(SPLITS,NAMES):
        full=select(strong,split=sp,scope='full');z=select(strong,split=sp,scope='cross_lane_common_clean') or full
        row(name,f"{int(full[0]['n']):,}→{int(z[0]['n']):,}",before_after(z,'natural'),before_after(z,'uniform'))
    h('## 2024년 9·12월과 외부 기관')
    text.append('두 달 모두 Q1 훈련보다 앞선 같은 CESNET 망이다. raw와 strict는 같은 달에서 상당수가 겹치는 대안 표본이다. 일반 F1은 서비스별 추출률 역수 가중치로 추정했다. 관측 균등 F1은 실제로 존재하는 서비스만 평균한다. 전체 지원·선택 행을 추가 제외한 결과는 [시드별 표](historical/per_seed.csv)에 있다.')
    header('월·표본','N / 관측종','기존→새 일반 % (20분모)','기존→새 균등 % (20분모)','기존→새 관측 균등 %')
    for mo in ('202409','202412'):
        for kind in ('strict','raw'):
            v=select(hist,month=mo,kind=kind,scope='full')
            row(mo+' '+kind,f"{int(v[0]['n']):,} / {v[0]['classes']}",*[before_after(v,k) for k in ('estimated_natural20','uniform20','observed_uniform')])
    h('외부에서는 전체 20개에서 argmax하되 표본이 있는 서비스의 재현율을 평균했다. Technion은 9종 204흐름, Tehran은 3종 37흐름이다. 새 국가와 전체 20종의 자연 F1을 이 두 수치에서 추정하기 어렵다.')
    header('기관','시드','기존→새 관측서비스 균등 재현율 %','기존→새 정답 수')
    for site in ('Technion','Tehran'):
        for s in ('301','302'):
            v=select(ex,site=site,seed=s);o=select(v,family='baseline')[0];n=select(v,family='champion')[0]
            row(site,s,f"{100*float(o['balanced_recall']):.2f}→{100*float(n['balanced_recall']):.2f}",f"{o['correct']}→{n['correct']} / {n['n']}")
    h('## 가중치와 배포')
    text.append('기존 교사의 고유 신경망 파라미터는 2,547,814개, 새 교사는 3,130,618개다. 두 TCNET 인코더 각각 686,613개, Q1 단일 선형 8,980개, 각 MLP 582,804개다. MLP가 기존 2개에서 3개가 된다. 두 모델이 시드 안에서 공유하는 트리는 301이 5,200개, 302가 3,400개다. 새 MLP의 두 내부 층·정규화·출력층을 전부 학습했다. [전체 파라미터·버퍼별 변화](analysis/weight_deltas.csv)에서 각 텐서의 이름, 형상, 초기·최종·차이 L2, 변경 원소 수를 확인할 수 있다. 변화량이 개별 서비스의 인과적 기여도를 뜻하지 않는다.')
    header('시드','실제 모델상태 byte 기존→새','배치1 CPU p50 ms','배치1 CPU p95 ms')
    for s,mb,mc,t1,t2 in [(301,12593884,14928331,'4.723→4.943','5.698→5.914'),(302,11862435,14196882,'4.301→4.424','5.261→5.358')]:
        row(s,f'{mb:,}→{mc:,}',t1,t2)
    text.append('한 상태 파일에 신경망·공유 정규화·고정 투영·혼합 계수·클래스명·시드의 전체 트리를 1번씩 담았다. 공유 코드·런타임·작업 메모리는 크기에서 제외한다. 네 패키지 모두 20종×16흐름에서 원 serving과 확률차 최대 0.0. 동일 데이터 256개×3회, 64개 warmup, 행 안에서 모델 호출 순서를 무작위로 한 단일 CPU 스레드의 elapsed time이다. 동시 연구 작업이 실행된 기기다. [상태물](extended/deployment/receipt.json) · [측정 원자료](extended/deployment/latency.json)')
    h('## 주장 범위')
    text.extend(['- 과거 혼합20 공통행에서 관찰한 53.90→73.67→78.11→78.43%는 동일 조건의 단일 요인 연쇄가 아니다. 첫 구간은 학습 시기·양·학습 일정이 함께 바뀌었다. 뒤는 보관한 Q1 단일→결합→트리 순서다. 이번 새 통제 표가 개별 질문을 직접 비교한다. 원 중간발표 4천행과 각 신규 통제 4천행은 서로 다른 선택목록이다. 고정 업데이트 수에서 자료를 추가했으므로 행당 노출 횟수까지 동일한 실험은 아니다.',
    '- 이번 4천과 1만6천은 적합에 투입한 행 수다. 원천 정제에 1,132,863개 라벨, 개별 모델선택에 후기 3월 87,145개 라벨을 참조했다. 엄격한 구매비용 4천·1만6천을 실증한 것으로 간주하기 어렵다. Jan-only도 후기 3월 정답으로 선택했기 때문에 1월 현장 배포 실험과 구분한다.',
    '- 학교 4·5월의 ID와 PPI는 이전 데이터 준비의 제외목록에 참여했다. 과거 연구팀이 이미 열람한 월을 재사용했다. 일자 쌍 재표집 95% 구간과 7일 블록·시드 재표집 민감도는 관측한 망과 월의 반복변동이다. 여러 가설을 동시에 보정하거나 새로운 기관 간 분산을 추정한 값은 아니다.',
    '- 혼합20 후보 목록에는 Hangouts·Meet가 없다. 이 두 서비스나 전체 53종, 폐쇄형 범위를 벗어난 서비스의 성능과 직접 합치지 않는다. 외부 관측 서비스의 재현율로 20종 세계 최고 성능을 주장할 수 없다.',
    '', '[실행 및 추론](RUN.md) · [5시드 점수](analysis/matrix_point.csv) · [일자 대응구간](analysis/matrix_paired.csv) · [운영 교사 변화](analysis/extended_paired.csv) · [외부 분모](extended/external.csv)'])
    out=[]
    for line in text:
        if out and line and out[-1] and (line.startswith('|') != out[-1].startswith('|')):out.append('')
        out.append(line)
    (HERE/'RESULTS.md').write_text('\n'.join(out).strip()+'\n')


if __name__=='__main__':main()
