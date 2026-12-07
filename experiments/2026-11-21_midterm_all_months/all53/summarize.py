"""Check the four Colab predictions against the original 53-class XS holdout."""
from pathlib import Path
import csv
import importlib.util
import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CACHE=BASE.parent/'2026-11-15_overnight53_local/data'
# The sibling summary also has the name summarize, so load its date bootstrap by path.
spec=importlib.util.spec_from_file_location('flow_summary',BASE/'flow_calibration/summarize.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def save(filename,columns,rows):
    with (HERE/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    p=json.loads((HERE/'protocol.json').read_text())
    results=HERE/'results'
    test=json.loads((results/'all53_test.json').read_text())
    group=p['cohorts']['all53']
    labels=group['classes']
    assert group['codes']==list(range(53))
    rows=np.load(CACHE/'test_indices.npy')
    split=np.load(CACHE/'split.npy',mmap_mode='r')
    assert np.array_equal(rows,np.flatnonzero(split==p['test_split']))
    gold,months,days=[np.load(CACHE/f'{n}.npy',mmap_mode='r')[rows] for n in ('y','month','day')]
    codes=np.arange(len(labels))
    names={'packet':'기존 M2','packet_bias':'판정 보정만','flow':'전체 흐름 통계만 추가','flow_bias':'통계와 보정'}
    support=np.bincount(gold,minlength=len(labels))
    assert np.all(support>0)
    scores={}
    service={}
    monthly=[]
    with np.load(results/'all53_predictions.npz') as predictions:
        assert np.array_equal(predictions['packet'],np.load(results/'all53_prediction.npy'))
        assert test['base_mismatches']==0
        for key in names:
            pred=predictions[key]
            cm=confusion_matrix(gold,pred,labels=codes)
            assert np.array_equal(cm,test['scores'][key]['confusion'])
            service[key]=f1_score(gold,pred,average=None,labels=codes)
            scores[key]=(service[key].mean(),accuracy_score(gold,pred))
            assert np.allclose(scores[key],[test['scores'][key][s] for s in ('macro_f1','accuracy')],
                               atol=1e-14,rtol=0)
            for m in p['months']:
                i=months==m
                monthly.append([m,names[key],int(i.sum()),f1_score(gold[i],pred[i],average='macro',labels=codes,
                                                                    zero_division=0),accuracy_score(gold[i],pred[i])])
        bootstrap=prior.paired_day_f1(gold,predictions,months,days,len(labels))
    delta=[]
    for a,b in [('packet_bias','packet'),('flow','packet'),('flow_bias','packet'),('flow_bias','flow')]:
        lo,hi=np.percentile(100*(bootstrap[a]-bootstrap[b]),[2.5,97.5])
        delta.append([names[a],names[b],100*(scores[a][0]-scores[b][0]),lo,hi])
    save('scores.csv',['조건','시험 건수','Macro-F1','정확도'],
         [[names[k],len(gold),*scores[k]] for k in names])
    save('differences.csv',['조건','비교 조건','Macro-F1 차이 (%p)','날짜 95% 하한 (%p)','날짜 95% 상한 (%p)'],delta)
    save('months.csv',['월','조건','시험 건수','Macro-F1','정확도'],monthly)
    svc=[[label,int(support[j]),*[service[k][j] for k in names]] for j,label in enumerate(labels)]
    save('services.csv',['라벨','시험 건수',*names.values()],svc)
    counts=test['counts']
    report=['# 53개 전체 라벨의 QUIC 흐름 분류 성능','',
            f"2024년 6월부터 2025년 5월까지의 CESNET-QUICEXT-25 XS 자료에서 서비스 50개와 배경 3개를 함께 분류했다. "
            f"네 조건 모두 같은 {len(gold):,}개 시험 흐름에 예측했다.",'',
            '| 조건 | Macro-F1 | 정확도 | 기존 대비 Macro-F1 |','|---|---:|---:|---:|']
    for k,name in names.items():
        f1,acc=scores[k]
        change='기준' if k=='packet' else f"{100*(f1-scores['packet'][0]):+.2f}%p"
        report.append(f'| {name} | {f1:.2%} | {acc:.2%} | {change} |')
    report+=['','## 실험 조건','',
             f"- 단일 시드 201, 학습 {counts['train']:,}건, 보정 {counts['calibration']:,}건, "
             f"검증 {counts['selection']:,}건, 시험 {counts['test']:,}건이다. 각 분할에는 12개월이 모두 들어 있다. "
             "첫 30패킷의 크기와 방향이 일치하는 흐름들은 같은 분할에 배치했다.",
             '- 코랩 L4에서 직전 20종·13종과 같은 설정으로 M2를 2에포크 미세조정했다. 처음 최대 30개 패킷의 크기·방향·시간간격을 입력했다.',
             '- 전체 흐름 조건에서는 M2를 고정했다. 흐름이 끝난 뒤의 양방향 바이트·패킷 수, 지속시간, 크기·시간 히스토그램을 69개 특징으로 변환했다. '
             '이를 읽는 통계층을 3에포크 학습한 뒤 그 출력을 M2의 점수에 더했다.',
             '- 판정 보정은 별도 보정 분할에서 서비스별 점수에 더할 상수를 학습했다. 에포크와 보정 강도는 검증 분할에서 선택했다.',
             '- Macro-F1은 배경 3개를 포함한 53개 라벨의 F1을 동일 비중으로 평균했다. 정확도는 실제 시험 빈도로 계산했다. '
             '차이 CSV의 95% 구간은 월별로 시험 날짜를 1,000회 복원 추출해 계산한 고정 모델의 시험 날짜 변동이다.',
             '', '[조건별 수치](scores.csv) · [월별 성능](months.csv) · [조건 간 차이](differences.csv) · [모델과 보정값](results.zip)',
             '', '## 라벨별 F1','', '[53개 라벨 CSV](services.csv)','',
             '| 라벨 | 시험 건수 | 기존 M2 | 판정 보정만 | 통계만 추가 | 통계와 보정 |','|---|---:|---:|---:|---:|---:|']
    for label,n,*values in svc:
        report.append('| '+' | '.join([label,f'{n:,}',*[f'{v:.2%}' for v in values]])+' |')
    (HERE/'결과.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report[:10]))


if __name__=='__main__':
    main()
