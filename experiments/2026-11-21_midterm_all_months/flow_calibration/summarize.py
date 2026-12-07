"""Re-score all four paired predictions against original local test rows."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CACHE=BASE.parent/'2026-11-15_overnight53_local/data'
P=json.loads((HERE/'protocol.json').read_text())
NAMES={'google_included20':'혼합 20종','google_only20':'구글만 20종','non_google13':'구글 제외 13종'}
ARMS={'packet':'기존 M2','packet_bias':'판정 보정','flow':'전체 흐름 통계','flow_bias':'통계와 보정'}


def save(name, fields, rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def paired_day_f1(gold, predictions, month, day, k):
    """Resample observed dates within each month, using the same dates for every arm."""
    dates,group=np.unique(np.column_stack((month,day)),axis=0,return_inverse=True)
    rng=np.random.default_rng(201)
    weights=np.empty((1000,len(dates)),dtype='f8')
    for m in np.unique(month):
        mask=dates[:,0]==m
        n=int(mask.sum())
        weights[:,mask]=rng.multinomial(n,np.full(n,1/n),size=len(weights))
    def counts(labels,mask):
        return np.bincount(group[mask]*k+labels[mask],minlength=len(dates)*k).reshape(len(dates),k)
    true_counts=counts(gold,slice(None))
    samples={}
    for arm in ARMS:
        pred=predictions[arm].astype('i8')
        tp=weights@counts(gold,pred==gold)
        denom=weights@(true_counts+counts(pred,slice(None)))
        samples[arm]=np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0).mean(1)
    return samples


def main():
    source,split,months,days=(np.load(CACHE/f'{k}.npy',mmap_mode='r') for k in ('y','split','month','day'))
    scores,monthly,services,diffs=[],[],[],[]
    report=['# 전체 흐름 통계와 판정 보정의 효과','',
            '같은 M2 모델과 같은 12개월 시험 흐름에서 네 조건을 비교했다. 표의 단위는 %다. '
            'Macro-F1은 시험 데이터의 원래 서비스 빈도를 유지해 계산한 서비스별 F1의 평균이다.','',
            '| 서비스 구성 | 시험 건수 | 기존 M2 | 보정만 | 통계만 | 통계와 보정 | 결합 − 기존 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    acc_table,choices=[],[]
    mismatch_total=0
    for name,display in NAMES.items():
        codes=P['cohorts'][name]['codes']
        classes=P['cohorts'][name]['classes']
        ref=np.load(BASE/'results'/f'{name}_prediction.npy')
        remote=json.loads((HERE/'results'/f'{name}_test.json').read_text())
        settings=json.loads((HERE/'results'/f'{name}_settings.json').read_text())
        rows=np.flatnonzero((split==3)&np.isin(source,codes))
        lut=np.full(53,-1)
        lut[codes]=np.arange(len(codes))
        gold=lut[source[rows]]
        month=months[rows]
        f1s,accs={},{}
        with np.load(HERE/'results'/f'{name}_predictions.npz') as pred:
            mismatch=int(np.count_nonzero(pred['packet']!=ref))
            assert mismatch==remote['base_mismatches']
            mismatch_total+=mismatch
            for key,arm in ARMS.items():
                value=pred[key]
                assert value.shape==gold.shape
                cm=confusion_matrix(gold,value,labels=np.arange(len(codes)))
                assert np.array_equal(cm,remote['scores'][key]['confusion'])
                f1s[key]=float(f1_score(gold,value,average='macro'))
                accs[key]=float(accuracy_score(gold,value))
                assert np.allclose([f1s[key],accs[key]],
                    [remote['scores'][key]['macro_f1'],remote['scores'][key]['accuracy']],rtol=0,atol=1e-14)
                scores.append([display,arm,len(rows),f1s[key],accs[key]])
                for m in P['months']:
                    take=month==m
                    monthly.append([display,arm,m,int(take.sum()),f1_score(gold[take],value[take],
                        average='macro',labels=np.arange(len(codes))),accuracy_score(gold[take],value[take])])
                for cls,support,f1 in zip(classes,cm.sum(1),f1_score(gold,value,average=None,labels=np.arange(len(codes)))):
                    services.append([display,arm,cls,support,f1])
            bootstrap=paired_day_f1(gold,pred,month,days[rows],len(codes))
        for a,b in [('packet_bias','packet'),('flow','packet'),('flow_bias','packet'),('flow_bias','flow')]:
            lo,hi=np.percentile(100*(bootstrap[a]-bootstrap[b]),[2.5,97.5])
            diffs.append([display,ARMS[a],ARMS[b],100*(f1s[a]-f1s[b]),100*(accs[a]-accs[b]),lo,hi])
        report.append('| '+' | '.join([display,f'{len(rows):,}',*[f'{100*f1s[k]:.2f}' for k in ARMS],
                                       f"{100*(f1s['flow_bias']-f1s['packet']):+.2f}%p"])+' |')
        acc_table.append('| '+' | '.join([display,*[f'{100*accs[k]:.2f}' for k in ARMS]])+' |')
        c=remote['counts']
        choices.append(f"- {display}은 학습 {c['train']:,}건, 보정 {c['calibration']:,}건, 검증 {c['selection']:,}건, "
                       f"시험 {c['test']:,}건을 사용했다. 통계층은 {settings['selected_epoch']}에포크에서 선택했다.")
    report+=['','## 정확도 (%)','','| 서비스 구성 | 기존 M2 | 보정만 | 통계만 | 통계와 보정 |',
             '|---|---:|---:|---:|---:|',*acc_table,'','## 학습 및 평가 조건','',
             '- 2024년 6월부터 2025년 5월까지 CESNET-QUICEXT-25 XS를 섞었다. 첫 30패킷의 크기·방향이 같은 흐름은 '
             '같은 분할에 속한다. 네 조건은 같은 순서의 시험 흐름을 사용한다.',
             '- 기존 M2는 크기·방향·시간간격을 읽는다. 가중치를 고정한 뒤, 양방향 바이트·패킷 수, 지속시간, 크기·시간간격 '
             '히스토그램 37개 값에서 비율·로그 특징 69개를 만들었다. 이 특징만 읽는 MLP의 출력을 M2 점수에 더했다. '
             '통계층만 정답으로 3에포크 학습하고 검증 Macro-F1으로 에포크를 선택했다. 전체 통계는 흐름 종료 후에 얻는다.',
             '- 보정은 서비스별 점수에 상수를 더한 뒤 가장 큰 서비스를 고르는 방식이다. 기존 M2와 통계 추가 모델 각각에 '
             '대해 보정 전용 분할에서 Macro-F1을 높이는 상수를 맞추고 검증 분할에서 적용 강도를 골랐다. '
             '원본 시험 예측을 보고 보정값이나 학습 설정을 바꾸지 않았다.',
             '- 단일 시드 201로 얻은 같은 기간의 보류 시험 결과다. 기존 모델과 시험셋은 직전 실험에서 이미 평가했다.',
             '- 효과 차이 CSV의 95% 구간은 같은 월 안에서 시험 날짜를 1,000회 복원 추출한 결과다. '
             '각 반복에서 모든 모델에 같은 날짜를 적용했다. 구간은 고정된 모델에서 시험 날짜에 따른 변동을 나타낸다.',
             *choices, f'- 이전 실행의 M2와 이번 기준 모델의 시험 예측 불일치는 세 구성 합산 {mismatch_total:,}건이다.',
             '','[조건별 수치](scores.csv) · [효과 차이](differences.csv) · [12개월별 수치](months.csv) · '
             '[서비스별 F1](services.csv) · [모델과 보정값 및 예측](results.zip)']
    save('scores.csv',['cohort','condition','test_n','macro_f1','accuracy'],scores)
    save('differences.csv',['cohort','condition','comparison','macro_f1_delta_pp','accuracy_delta_pp',
                           'macro_f1_day_ci_low_pp','macro_f1_day_ci_high_pp'],diffs)
    save('months.csv',['cohort','condition','month','test_n','macro_f1','accuracy'],monthly)
    save('services.csv',['cohort','condition','service','test_n','f1'],services)
    (HERE/'결과.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report[:19]),'\nbase_mismatches',mismatch_total)


if __name__=='__main__':
    main()
