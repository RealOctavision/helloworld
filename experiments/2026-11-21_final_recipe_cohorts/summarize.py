"""Recompute scores locally from row-aligned Colab predictions and original labels."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

H=Path(__file__).resolve().parent
E=H.parent
NAMES={'google_included20':'혼합 20종','google_only20':'구글만 20종','non_google13':'구글 제외 13종','all53':'전체 53종'}


def read(p):
    return json.loads(p.read_text())


def arr(p):
    return np.load(p,mmap_mode='r')


def score(y,p,k):
    cm=np.bincount(y.astype('i8')*k+p,minlength=k*k).reshape(k,k)
    denom=cm.sum(1)+cm.sum(0)
    f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(k),where=denom>0)
    return len(y),f1.mean(),np.trace(cm)/len(y),cm


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    protocol=read(H/'protocol.json')
    fresh=E/'2026-11-18_report_followup/remote/fresh'
    xs=E/'2026-11-15_overnight53_local/data'
    splits={}
    for split,folder in [('test',fresh),('xs_test',xs)]:
        ix=arr(xs/'test_indices.npy') if split=='xs_test' else slice(None)
        y,m,ids=(arr(folder/(key+'.npy'))[ix] for key in ('y','month','id'))
        assert hashlib.sha256(np.asarray(ids,dtype='<i8')).hexdigest()==protocol['splits'][split]['id_sha256']
        splits[split]=(y,m)
    rows=[];monthly=[];service=[]
    for name,label in NAMES.items():
        info=protocol['cohorts'][name]
        codes,k=info['codes'],len(info['codes'])
        mapping=np.full(53,-1,dtype='i8')
        mapping[codes]=np.arange(k)
        out=H/'results'/name
        rec={'구성':label,'패킷 CNN 학습 건수':read(out/'base.json')['rows'],'흐름 통계 결합 학습 건수':read(out/'joint.json')['rows']}
        assert rec['흐름 통계 결합 학습 건수']==read(out/'tree.json')['rows']
        for split,headline in [('test','주 시험'),('xs_test','XS 시험')]:
            target,months=splits[split]
            iy=mapping[target]>=0
            y,m=mapping[target[iy]],months[iy]
            p=mapping[arr(out/(split+'_pred.npy'))]
            n,f1,acc,cm=score(y,p,k)
            metrics=read(out/(split+'.json'))
            assert np.array_equal(cm,metrics['overall']['confusion'])
            assert n==metrics['overall']['rows'] and abs(f1-metrics['overall']['macro_f1'])<1e-12 and abs(acc-metrics['overall']['accuracy'])<1e-12
            rec.update({headline+' 건수':n,headline+' Macro-F1':f1,headline+' 정확도':acc})
            for mo in protocol['months']:
                keep=m==mo
                count,vf,va,mc=score(y[keep],p[keep],k)
                assert np.array_equal(mc,metrics['by_month'][str(mo)]['confusion'])
                monthly.append(dict(구성=label,시험= headline,월=mo,건수=count,**{'Macro-F1':vf,'정확도':va}))
            for j,svc in enumerate(info['classes']):
                service.append(dict(구성=label,시험=headline,서비스=svc,시험건수=int(cm.sum(1)[j]),F1=metrics['overall']['f1'][j]))
        rows.append(rec)
    save_csv(H/'scores.csv',rows)
    save_csv(H/'months.csv',monthly)
    save_csv(H/'services.csv',service)
    old=np.asarray(arr(E/'2026-11-18_report_followup/remote/fresh_results/always.npy'))
    new=arr(H/'results/all53/test_pred.npy')
    y,_=splits['test']
    _,oldf,olda,_=score(y,old,53)
    _,newf,newa,_=score(y,new,53)
    verification=dict(test_rows=len(y),original_macro_f1=float(oldf),original_accuracy=float(olda),
                      retrained_macro_f1=float(newf),retrained_accuracy=float(newa),
                      same_prediction_rows=int((old==new).sum()),original_prediction_agreement=float((old==new).mean()))
    original_base=read(E/'2026-11-15_target90_colab/runs/fresh_position_100000_with_ipt_s815/complete.json')
    original_joint=read(E/'2026-11-15_weak8_colab/runs/context_stats_with_ipt/complete.json')
    original_tree=read(E/'2026-11-15_weak8_colab/frozen.json')['models']['whole_flow_with_ipt']['model_sha256']
    for key,ref in [('base',original_base),('joint',original_joint)]:
        digest=read(H/('results/all53/'+key+'.json'))['batch_order_sha256']
        assert digest==ref['batch_order_sha256']
        verification[key+'_batch_order_sha256']=digest
    assert read(H/'results/all53/tree.json')['sha256']==original_tree
    verification['original_and_retrained_tree_sha256']=original_tree
    (H/'reproduction.json').write_text(json.dumps(verification,indent=2)+'\n')
    report=['# 최종 모델로 다시 학습한 서비스 구성별 성능','',
            '2024년 6월부터 2025년 5월까지의 QUIC 흐름을 사용했다. 중간발표 때 정한 서비스 목록에 맞춰 학습·보정·검증·시험 행을 골랐다. 각 구성은 공개 가중치에서 독립적으로 학습했다. 주 시험은 기존 89.81%를 산출한 2,371,448건에서, XS 시험은 앞선 중간발표 비교에 쓴 912,170건에서 해당 구성의 흐름을 추렸다. 두 시험 모두 12개월을 포함한다.','',
            '| 구성 | 결합 모델 학습 건수 | 주 시험 건수 | 주 시험 Macro-F1 | 주 시험 정확도 | XS 시험 Macro-F1 | XS 시험 정확도 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        report.append('| {} | {:,} | {:,} | {:.2%} | {:.2%} | {:.2%} | {:.2%} |'.format(*[r[c] for c in ('구성','흐름 통계 결합 학습 건수','주 시험 건수','주 시험 Macro-F1','주 시험 정확도','XS 시험 Macro-F1','XS 시험 정확도')]))
    report+=['','Macro-F1은 구성에 포함된 각 라벨의 F1을 같은 비중으로 평균했다. 전체 53종은 서비스 50개와 배경 3개를 포함한다. 표의 점수는 고정 시드 1회 실험에서 12개월 시험 흐름을 합쳐 계산했다.','',
             '## 학습과 판정','',
             '첫 30개 패킷의 크기·방향·도착 간격을 쓰는 위치 기반 CNN을 48,000회 학습했다. 8,000회마다 검증해 고른 체크포인트에 양방향 바이트·패킷 수, 흐름 지속시간과 히스토그램에서 만든 69개 특징을 결합해 16,000회 더 학습했다. 같은 흐름 특징으로 깊이 9인 XGBoost를 400라운드 학습했다. 신경망 점수 75%, 트리 점수 25%를 합쳤다. 클래스 빈도 차이와 서비스별 점수 편향을 보정하고 첫 30개 안에서 관측한 패킷 수에 따라 보정량을 조정했다. 보정값은 보정 분할에서 학습하고 보정 강도는 검증 분할에서 골랐다.','',
             f"전체 53종의 원래 주 시험 Macro-F1은 {oldf:.4%}, 이번 재학습은 {newf:.4%}였다. 같은 흐름에서 두 모델의 예측 일치율은 {(old==new).mean():.4%}였다. 두 신경망의 학습 표본 순서와 XGBoost 파일 체크섬은 원래 실험과 일치했다.",'',
             '[구성별 점수](scores.csv) · [월별 점수](months.csv) · [서비스별 F1](services.csv) · [학습 설정과 서비스 목록](protocol.json)']
    (H/'결과.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    print(verification)

if __name__=='__main__':
    main()
