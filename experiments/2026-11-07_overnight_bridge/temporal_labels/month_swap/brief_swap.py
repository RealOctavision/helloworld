import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
SWAP=Path(__file__).resolve().parent
sys.path.insert(0,str(SWAP.parent))
from core import HERE,SEEDS,digest,write_json


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    r=json.loads((SWAP/'scoring_receipt.json').read_text())
    for f,h in r['files'].items(): assert digest(SWAP/f)==h
    s=read(SWAP/'scores.csv');e=read(SWAP/'effects.csv');sd=read(SWAP/'service_deltas.csv')
    def sel(data,**kwargs):return [row for row in data if all(row[k]==str(v) for k,v in kwargs.items())]
    out=['# 같은 4천 행 중 약 3분의 1만 2월로 교환한 직접 대조','',
         '1월 말 자료와 2월 말 자료를 따로 재추출한 실험에서 후자가 3~5월에 크게 높았다. 왜 달라졌는지 살펴보려고 추가한 사후 원인 검사다. 12·1월에는 같은 패킷열뿐 아니라 행 ID·배치 안의 자리까지 그대로 두고 11월 자리만 바꿨다. A는 최초 11월 원본, N은 다른 11월, F는 2월이다. 어떤 조건이든 서비스별 200, 전체 4,000이고 W46 선형교사, CE 학생, KD 학생의 초기값·표본 인덱스·증강·학습량을 고정했다.','']
    for seed in SEEDS:
        d=json.loads((SWAP/'data'/f'{seed}_design.json').read_text())
        out += [f"- 시드 {seed}에서 {d['common_rows']:,}건을 완전히 고정하고 {d['swapped_rows']:,}건만 바꿨다. 서비스별 후보를 같은 수로 맞춘 뒤 N과 F에 같은 무복원 추출 확률을 적용했다."]
    out+=['','## 고정된 미래 시험월에서의 일반 Macro-F1','',
         'A·N·F 점수는 두 시드 평균, 차이는 %p다. 95% 열은 같은 날짜를 두 시드·두 모델에서 함께 추출한 점별 구간이다. 원래 클래스별 모집단 확률로 가중했으며 과거 학습과 입력이 겹치는 시험행을 공통 제거했다.','',
         '|시험|모델|A 원본|N 다른 11월|F 2월|N−A|F−A|F−N 시드701 / 702|F−N 평균 [95%]|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in [202503,202504,202505]:
        for m in ['linear','prefix3_ce','prefix3_kd']:
            vals=[np.mean([100*float(z['macro_f1']) for z in sel(s,target=t,arm=a,method=m)]) for a in ['anchor','nov_placebo','feb_swap']]
            q,=sel(e,target=t,a='feb_swap',b='nov_placebo',method=m,metric='macro_f1')
            row=[str(t),m,*[f'{z:.2f}' for z in vals],f'{vals[1]-vals[0]:+.2f}',f'{vals[2]-vals[0]:+.2f}',
                 f"{float(q['delta_701_pp']):+.2f} / {float(q['delta_702_pp']):+.2f}",
                 f"{float(q['mean_pp']):+.2f} [{float(q['paired_day_q025_pp']):+.2f}, {float(q['paired_day_q975_pp']):+.2f}]"]
            out+=['|'+'|'.join(row)+'|']
    out+=['','## 5월 서비스별 차이','',
       '일반 F1 차이(%p)를 모든 서비스에 대해 F−N 두 시드 평균으로 표시한다. 어떤 클래스가 바뀐 입력의 효과를 받았는지 탐색한다. 각 서비스 점수에는 다른 서비스에서 유입된 오탐도 작용한다.','',
       '|서비스|교사|CE 학생|KD 학생|','|---|---:|---:|---:|']
    for svc in sorted({v['service'] for v in sd}):
        row=[svc]
        for m in ['linear','prefix3_ce','prefix3_kd']:
            q,=sel(sd,target=202505,a='feb_swap',b='nov_placebo',method=m,service=svc)
            row.append(f"{float(q['mean_f1_pp']):+.2f}")
        out+=['|'+'|'.join(row)+'|']
    out+=['','## 무엇을 말할 수 있나','',
        'A→N은 오래된 같은 달에서 새 흐름을 다시 뽑은 영향이다. F−N은 두 처리 모두 동일한 12·1월 예시·클래스별 11월 자리·훈련량을 유지하면서 나머지 자리를 11월 또는 2월에서 뽑아 채운 차이다. 특정 업데이트나 서비스 제공자의 정책 변화 등 물리적 원인은 이 설계에서 분리하지 않는다. 2월 자료 추가의 효과가 확인되더라도 예산 B를 고정한 **교환** 결과이며 기존 예시를 모두 유지하고 새로운 B를 추가한 경우로 해석하면 안 된다.',
        '','처음 확인한 시간차의 설명을 위해 이미 이전 프로젝트에서 반복 확인한 3~5월 시험을 다시 사용했다. 새로운 기관·새로운 월에서의 독립 증거는 별도다. 1차 후보 은행을 만드는 데는 서비스 라벨을 이미 확인했고, 이 표의 4천 건은 균형 적합 행 수다. 실제 4천 건만 조회하는 검사는 상위 paid_labels 폴더에 있다.','',
        '54셀 전체·균등 Macro-F1·accuracy는 scores.csv, 서비스 지원수·정밀도·재현율은 service_scores.csv, 세 가지 모든 차이와 불확실성은 effects.csv, 서비스별 시드 차이는 service_deltas.csv, 후보의 조건부 추출확률은 data/*_design.json에 기록했다.','']
    for v in r['samples']:
        out += [f"- {v['target']} 원래 층화표본 {v['original']:,}건, 추가 제외 {v['additional_exclusions']:,}건, 동일 평가 {v['common_n']:,}건."]
    (SWAP/'RESULTS.md').write_text('\n'.join(out)+'\n')
    n_check=0
    for t in [202503,202504,202505]:
        with np.load(SWAP/f'pred_{t}.npz') as p,np.load(HERE/'data'/f'query_{t}.npz') as d:
            o=np.argsort(d['id']);indices=o[np.searchsorted(d['id'][o],p['id'])]
            np.testing.assert_equal(d['id'][indices],p['id'])
            y=d['y'][indices];w=(d['population']/d['support'])[y]
            for seed in SEEDS:
                for a in ['anchor','nov_placebo','feb_swap']:
                    q,=sel(s,target=t,seed=seed,method='prefix3_kd',arm=a)
                    np.testing.assert_allclose(float(q['macro_f1']),f1_score(y,p[f'{seed}_{a}_prefix3_kd'],average='macro',sample_weight=w),rtol=1e-10)
                    n_check+=1
    write_json(SWAP/'verification.json',dict(sklearn_metric_cells_recomputed=n_check,score_integrity=digest(SWAP/'scoring_receipt.json')))


if __name__=='__main__':main()
