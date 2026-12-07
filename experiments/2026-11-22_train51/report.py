"""Write the completed results using only the saved paired evaluations."""
import csv
import json
from pathlib import Path

R=Path(__file__).resolve().parent
def main():
    data=json.loads((R/'comparison.json').read_text())
    with (R/'seeds.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    test=data['test']; base=test['merged53']; new=test['trained51']
    delta=100*(new['macro_f1']-base['macro_f1'])
    at_target='95%에 도달했다' if new['macro_f1']>=.95 else f"95%까지 {95-100*new['macro_f1']:.2f}%p 남았다"
    lines=['# 배경 3종을 기타로 합쳐 51종으로 처음부터 학습한 결과','',
           f"주 시험의 51종 Macro-F1은 기존 예측을 합쳤을 때 {100*base['macro_f1']:.2f}%, 학습 정답부터 합쳤을 때 {100*new['macro_f1']:.2f}%였다. 차이는 {delta:+.2f}%p였고 {at_target}.",
           '',
           '| 시험 | 모델 | 51종 Macro-F1 | 50개 서비스 평균 F1 | 기타 F1 | 기타 → 서비스 (건, 실제 기타 중) | 서비스 → 기타 (건, 실제 서비스 중) |',
           '|---|---|---:|---:|---:|---:|---:|']
    for split,label in [('test','주 시험'),('blind','별도 확인')]:
        d=data[split]
        for key,arm in [('merged53','53종 학습 후 예측 병합'),('trained51','51종 재학습')]:
            m=d[key]
            lines.append(f"| {label} | {arm} | {100*m['macro_f1']:.2f}% | {100*m['named_macro_f1']:.2f}% | {100*m['other_f1']:.2f}% | {m['other_as_service']:,.1f} ({100*m['other_as_service_rate']:.2f}%) | {m['service_as_other']:,.1f} ({100*m['service_as_other_rate']:.2f}%) |")
    lines+=['','세 시드(815·816·817)의 산술평균이므로 건수에 소수가 생긴다. 시드마다 기존 모델과 새 모델에 같은 흐름을 한 번씩 넣었다. 기타를 서비스라고 부르면 해당 서비스의 오탐, 실제 서비스를 기타라고 부르면 해당 서비스의 누락으로 센다.','',
            '| 시험 | 시드 | 기존 Macro-F1 | 새 Macro-F1 | 차이 |','|---|---:|---:|---:|---:|']
    for split,label in [('test','주 시험'),('blind','별도 확인')]:
        for seed in (815,816,817):
            entries={r['model']:r for r in rows if r['split']==split and int(r['seed'])==seed}
            a,b=[100*float(entries[key]['macro_f1']) for key in ('merged53','trained51')]
            lines.append(f'| {label} | {seed} | {a:.3f}% | {b:.3f}% | {b-a:+.3f}%p |')
        ci=data[split]['delta_macro95_pp']
        print(label,'paired macro delta interval (pp)',ci,flush=True)
    with (R/'services.csv').open(encoding='utf-8-sig') as stream:
        service_rows=[r for r in csv.DictReader(stream) if r['split']=='test']
    names=sorted({r['service'] for r in service_rows})
    def average(name,arm,key):
        values=[float(r[key]) for r in service_rows if r['service']==name and r['model']==arm]
        assert len(values)==3
        return sum(values)/len(values)
    lines+=['','## 어느 서비스에서 기타와 혼동했나','',
            f"실제 서비스 흐름을 다른 이름의 서비스로 분류한 횟수는 세 시드 평균 {base['service_as_different_service']:,.0f}건에서 {new['service_as_different_service']:,.0f}건으로 바뀌었다. 아래는 51종 재학습 후 주 시험에서 기타와 가장 많이 혼동한 다섯 서비스다. 건수는 세 시드의 평균이며 Δ는 기존 예측 병합 대비 차이다.",'',
            '| 서비스 | 기타 → 해당 서비스 | Δ 건 | 해당 서비스 → 기타 | Δ 건 | 서비스 F1 |',
            '|---|---:|---:|---:|---:|---:|']
    for n in sorted(names,key=lambda n:-sum(average(n,'trained51',k) for k in ('other_as_this','this_as_other')))[:5]:
        a,b=(average(n,'trained51',k) for k in ('other_as_this','this_as_other'))
        da,db=a-average(n,'merged53','other_as_this'),b-average(n,'merged53','this_as_other')
        lines.append(f"| {n} | {a:,.0f} | {da:+,.0f} | {b:,.0f} | {db:+,.0f} | {100*average(n,'trained51','f1'):.2f}% |")
    lines+=['','정답이 기타였던 흐름은 원래 배경 라벨별로도 나눠 집계했다. 비율의 분모는 해당 배경의 주 시험 흐름 수다.','',
            '| 원래 배경 | 시험 흐름 수 | 서비스로 오탐한 비율(기존) | 서비스로 오탐한 비율(재학습) | 평균 건수 변화 |',
            '|---|---:|---:|---:|---:|']
    for name,s in test['background_false_positives'].items():
        old=sum(s['merged53'])/3; current=sum(s['trained51'])/3; count=s['rows']
        lines.append(f'| {name} | {count:,} | {100*old/count:.2f}% | {100*current/count:.2f}% | {current-old:+,.0f} |')
    lines+=['','## 평가 조건','',
            '기존 실험과 같은 공개 패킷 표현 가중치에서 시작했다. 원래 정답 중 `default-background`, `google-background`, `facebook-background`를 첫 샘플링 전에 기타로 합쳤다. 여기서 기타의 정답 범위는 이 세 라벨에 속한 흐름이다. 50개 서비스와 기타에 대해 CNN, 전체 흐름 결합 신경망, 통계 트리, 후보별 보정기를 학습했다. 추론 입력은 첫 30개 패킷 크기·방향·시간 간격과 흐름 통계 37개다.',
            '',
            '기본 CNN 학습 48,000회, 전체 흐름 결합 학습 16,000회, 트리 400라운드를 사용했다. 세 시드는 Colab L4 한 대에서 학습한 같은 51종 트리를 공유한다. 신경망은 시드 815를 Mac GPU에서, 816과 817을 같은 Colab L4에서 학습했다. 이전 학습에서 사용한 원본 4,734,409개 흐름을 유지했고, 학습 중 표집 확률과 보정값은 합친 라벨 기준으로 다시 계산했다.',
            '',
            f"주 시험 {test['rows']:,}건 중 기타는 {test['other']:,}건이고 별도 확인은 {data['blind']['rows']:,}건이다. 둘 다 기존 연구에서 사용한 같은 12개월의 자료다. 설정 선택은 개발 자료에서 마쳤다. 수집일별 변동은 같은 날을 같은 횟수로 추출한 1,000개 표본에서 두 모델의 차이를 구했다.",
            '',
            'Macro-F1 차이의 수집일 재표집 95% 구간은 주 시험 {:+.3f}~{:+.3f}%p, 별도 확인 {:+.3f}~{:+.3f}%p였다.'.format(*test['delta_macro95_pp'],*data['blind']['delta_macro95_pp']),
            '',
            '[시드별 점수와 경계 오탐](seeds.csv) · [50개 서비스별 오탐·누락](services.csv) · [재표집 결과](comparison.json) · [학습 조건](protocol.json)']
    (R/'결과.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
