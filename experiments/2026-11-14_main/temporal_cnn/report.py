"""Independently verify future predictions, then report temporal comparison."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support

HERE=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def score(y,pred,nll):
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=np.arange(20),zero_division=0)
    return dict(rows=len(y),accuracy=accuracy_score(y,pred),macro_precision=p.mean(),macro_recall=r.mean(),macro_f1=f.mean(),
        ce=float(nll.mean()),precision=p.tolist(),recall=r.tolist(),f1=f.tolist(),support=s.tolist(),
        confusion=confusion_matrix(y,pred,labels=np.arange(20)).tolist())

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=json.loads((HERE/'protocol.json').read_text());out=HERE/'evaluation'
    gate=json.loads((HERE/'training_verification.json').read_text())
    assert gate['status']=='verified_before_test_upload' and gate['protocol_sha256']==sha(HERE/'protocol.json')
    assert gate['selection_sha256']==sha(HERE/'training/selection.json') and gate['results_sha256']==sha(HERE/'training/results.json')
    train=json.loads((HERE/'training/results.json').read_text())['results']
    ev=json.loads((out/'results.json').read_text());assert ev['status']=='complete' and ev['models_unchanged']
    assert ev['selection_sha256']==gate['selection_sha256']
    assert json.loads((out/'selection_used.json').read_text())==json.loads((HERE/'training/selection.json').read_text())
    assert json.loads((out/'environment.json').read_text())==p['environment']
    for name,digest in p['code_hashes'].items():assert sha(HERE/name)==digest
    for name,digest in p['test_artifacts'].items():assert sha(HERE/'tests'/name)==digest
    tests={}
    for month in p['months']['test']:
        with np.load(HERE/'tests'/f'test_{month}.npz') as z:tests[month]={k:z[k] for k in ['id','y','common_size_dir_unseen']}
    assert len(ev['results'])==8
    cases={(r['seed'],r['arm'],r['month']):r for r in ev['results']}
    records=[]
    for r in train:
        records.append(dict(seed=r['seed'],arm=r['arm'],period='202502_validation',subset='full',metrics=dict(rows=4000,**r['validation'])))
    for seed in p['seeds']:
        for arm in p['arms']:
            name=f'{arm}_s{seed}';assert sha(HERE/'training'/name/'best.pt')==gate['models'][name]['best_sha256']
            pooled={k:[] for k in ['y','pred','nll','mask']}
            for month in p['months']['test']:
                r=cases[seed,arm,month];assert r['model_sha256']==gate['models'][name]['best_sha256']
                assert r['selected_updates']==gate['models'][name]['selected_updates']
                with np.load(out/f'{name}_{month}_predictions.npz') as z:pr=dict(z)
                assert np.array_equal(pr['id'],tests[month]['id']) and np.array_equal(pr['y'],tests[month]['y'])
                assert pr['pred'].shape==pr['y'].shape==pr['nll'].shape
                assert np.all((pr['pred']>=0)&(pr['pred']<20)) and np.isfinite(pr['nll']).all()
                masks=dict(full=np.ones(len(pr['y']),bool),common_size_dir_unseen=tests[month]['common_size_dir_unseen'])
                for subset,mask in masks.items():
                    verified=score(pr['y'][mask],pr['pred'][mask],pr['nll'][mask])
                    for key,value in verified.items():assert np.allclose(value,r[subset][key],rtol=0,atol=1e-12),(name,month,key)
                    records.append(dict(seed=seed,arm=arm,period=month,subset=subset,metrics=verified))
                for k in ['y','pred','nll']:pooled[k].append(pr[k])
                pooled['mask'].append(masks['common_size_dir_unseen'])
            pooled={k:np.concatenate(v) for k,v in pooled.items()}
            for subset,mask in [('full',np.ones(len(pooled['y']),bool)),('common_size_dir_unseen',pooled['mask'])]:
                records.append(dict(seed=seed,arm=arm,period='202504_202505_pooled',subset=subset,
                    metrics=score(pooled['y'][mask],pooled['pred'][mask],pooled['nll'][mask])))
    periods=['202502_validation','202504','202505','202504_202505_pooled'];means={};overall=[];service=[];seed_rows=[]
    for r in records:
        seed_rows.append(dict(seed=r['seed'],arm=r['arm'],period=r['period'],subset=r['subset'],
            **{k:r['metrics'][k] for k in ['rows','accuracy','macro_precision','macro_recall','macro_f1','ce']}))
    for period in periods:
        means[period]={}
        for subset in ['full','common_size_dir_unseen']:
            rr=[r for r in records if r['period']==period and r['subset']==subset]
            if not rr:continue
            means[period][subset]={}
            for arm in p['arms']:
                selected=[r['metrics'] for r in rr if r['arm']==arm];assert len(selected)==2
                assert selected[0]['support']==selected[1]['support']
                m={k:float(np.mean([r[k] for r in selected])) for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']}
                m.update(rows=selected[0]['rows'],support=selected[0]['support'])
                for k in ['precision','recall','f1']:m[k]=np.mean([r[k] for r in selected],axis=0).tolist()
                means[period][subset][arm]=m
                overall.append(dict(period=period,subset=subset,arm=arm,**{k:m[k] for k in ['rows','accuracy','macro_precision','macro_recall','macro_f1','ce']}))
            a,b=[means[period][subset][arm] for arm in p['arms']]
            assert a['support']==b['support']
            for i,name in enumerate(p['classes']):
                row=dict(period=period,subset=subset,service=name,support=a['support'][i])
                for arm in p['arms']:
                    for k in ['precision','recall','f1']:row[f'{arm}_{k}']=means[period][subset][arm][k][i]
                row['with_minus_no_f1_pp']=100*(row['with_ipt_f1']-row['no_ipt_f1']);service.append(row)
    summary=dict(status='verified',means=means,with_minus_no_f1_pp={period:100*(means[period]['full']['with_ipt']['macro_f1']-means[period]['full']['no_ipt']['macro_f1']) for period in periods},
        training_seconds=sum(r['elapsed_seconds'] for r in train),evaluation_seconds=ev['elapsed_seconds'],
        selection_frozen_before_test=True,verification=dict(eight_test_prediction_files_verified=True,
        primary_and_common_unseen_metrics_recomputed=True,pooled_metrics_computed_from_concatenated_predictions=True,models_unchanged=True))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    write_csv(out/'overall.csv',overall);write_csv(out/'per_seed.csv',seed_rows);write_csv(out/'services.csv',service)
    make_report(p,summary,train,service);plot(p,means)
    print(json.dumps(dict(status='verified',overall=overall,with_minus_no_f1_pp=summary['with_minus_no_f1_pp'],training_seconds=summary['training_seconds'],evaluation_seconds=summary['evaluation_seconds']),ensure_ascii=False))

def make_report(p,s,train,services):
    means=s['means'];periods=['202502_validation','202504','202505','202504_202505_pooled']
    labels={'202502_validation':'2월 검증','202504':'4월 테스트','202505':'5월 테스트','202504_202505_pooled':'4·5월 합산 테스트'}
    lines=['# 시간 분할 CNN: 시간간격 포함·제외','',
        '2026-11-15 완료. 2025년 1월에서 서비스당 1,000개(총 20,000개)를 학습하고, 2월 서비스당 200개(총 4,000개)로 모델을 선택했다. 4월 379,194개·5월 365,258개 전체를 고정 모델로 평가했다. 두 시드 701/702 평균이다.','',
        '| 평가 자료 | 표본 수 | 제외 정확도 | 포함 정확도 | 제외 Macro-F1 | 포함 Macro-F1 | 포함−제외 |','|---|---:|---:|---:|---:|---:|---:|']
    for period in periods:
        a,b=[means[period]['full'][arm] for arm in p['arms']]
        lines.append(f"| {labels[period]} | {a['rows']:,} | {100*a['accuracy']:.3f}% | {100*b['accuracy']:.3f}% | {100*a['macro_f1']:.3f}% | {100*b['macro_f1']:.3f}% | {100*(b['macro_f1']-a['macro_f1']):+.3f}%p |")
    lines+=['','합산 테스트는 각 모델에서 두 달의 예측을 합쳐 지표를 다시 계산한 뒤 두 시드 평균을 낸 값이다. 월별 F1을 단순 평균한 값이 아니다. 2월은 클래스 균등 검증, 4·5월은 실제 빈도 테스트이므로 검증→테스트 차이를 시간 경과만의 효과로 해석하지 않는다.','',
        '## 자료와 학습 조건','',
        '1월의 동일한 세 채널 입력 중복은 하나로 남기고 라벨 충돌 그룹은 모두 제외한 기존 정제를 검증해 재사용했다. 최소 지원량은 IMASDK 1,173개, Drive 1,190개이며 20개 서비스 모두 고유 1,000개가 가능했다. 각 시드는 1월 정제 풀에서 별도로 표집했고 같은 시드의 포함/제외 모델은 같은 ID를 사용했다. 2월은 그 월 안에서만 동일한 정제를 적용하고 서비스당 200개를 고정 선택했다. 3월은 사용하지 않았다.','',
        '첫 최대 30패킷의 SIZE·DIR·IPT만 입력에 사용한다. 제외 모델은 첫 학습부터 IPT를 0으로 둔다. IP·도메인·포트·날짜·패킷 내용은 모델 입력에 넣지 않는다. 동일 공개 QUIC22 사전학습 가중치와 새 분류층에서 네 모델을 새로 학습했으며 랜덤 분할에서 적합한 가중치를 재사용하지 않았다.','',
        '각 695,593파라미터, 15,650업데이트·200만 표본 처리·100회 데이터 순회·검증50회다. 40,000표본마다 배치128×312+64×1로 처리한다. AdamW(lr=1e-4, weight decay=1e-4), warmup1,565업데이트+cosine, 고정 사전학습 BN 통계, 학습 가능한 affine, 안정화 GeM, FP32/TF32 off를 동일하게 적용했다. 기존 랜덤 1,000개 비교와 학습 일정·GPU 환경도 일치한다.','',
        '2월 Macro-F1 최대, CE 최소, 이른 업데이트 순으로 선택했다. 네 체크포인트·선택 기록을 로컬로 내려받아 검증하고 해시를 고정한 후에만 테스트 ZIP을 업로드했다. 4·5월 결과를 본 뒤 재학습·설정 변경·모델 재선택은 하지 않았다.','',
        '| 시드 | 제외 선택 업데이트 | 포함 선택 업데이트 | 제외 2월 F1 | 포함 2월 F1 |','|---|---:|---:|---:|---:|']
    for seed in p['seeds']:
        a,b=[next(r for r in train if r['seed']==seed and r['arm']==arm) for arm in p['arms']]
        lines.append(f"| {seed} | {a['selected_updates']:,} | {b['selected_updates']:,} | {100*a['validation']['macro_f1']:.3f}% | {100*b['validation']['macro_f1']:.3f}% |")
    lines+=['','## 서비스별 테스트 F1','',
        '| 서비스 | 4월 수 | 4월 제외 | 4월 포함 | 5월 수 | 5월 제외 | 5월 포함 | 합산 제외 | 합산 포함 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    indexed={(r['period'],r['subset'],r['service']):r for r in services}
    for name in p['classes']:
        a,b,c=[indexed[period,'full',name] for period in periods[1:]]
        lines.append(f"| {name} | {a['support']:,} | {100*a['no_ipt_f1']:.2f}% | {100*a['with_ipt_f1']:.2f}% | {b['support']:,} | {100*b['no_ipt_f1']:.2f}% | {100*b['with_ipt_f1']:.2f}% | {100*c['no_ipt_f1']:.2f}% | {100*c['with_ipt_f1']:.2f}% |")
    lines+=['','전체·서비스별 Precision/Recall/F1 및 표본 수는 CSV에 모두 기록했다. 서비스별 월간 표본 수가 다르므로 표본이 적은 서비스의 변동을 함께 고려한다.','',
        '## 이번 결과의 해석','',
        '시간 포함은 두 시드의 4월·5월 모두 시간 제외보다 높았다. 합산 Macro-F1은 59.382→62.472%(+3.090%p), 정확도는 73.973→77.135%였다. 서비스17종의 합산 F1이 높아졌고 Drive·Docs·IMASDK 3종은 소폭 낮아졌다. Ads +9.27%p, Gstatic +8.15%p, WWW +6.76%p의 이득이 컸다.','',
        '시간 포함 모델에서도 Drive/Docs/Translate/IMASDK의 합산 정밀도는 각각 5.32/10.40/4.69/5.17%로 낮았다. 희소 서비스에 대한 오탐이 큰 문제다. 균등 학습·검증과 자연 빈도 테스트의 차이 및 시점 변화가 함께 있으므로, 어느 하나만을 성능 저하 원인으로 확정하지 않는다.','',
        '현재 판단은 제한된 투트랙 유지다. 합성 IPT 변형에서는 시간 포함이 민감했지만 이번 실제 후속 월 비교에서는 더 높았다. 따라서 시간 정보를 일괄 제거하는 결정을 확정하지 않고, 시간 포함을 후속 시점 성능 기준선으로 보존하며 시간 제외를 대응 비교군으로 유지한다. 두 모델 모두 이 시간 분할에서의 분류 성능 개선이 필요하다. 테스트 점수를 보고 모델·학습 설정을 바꾸지는 않았다.','',
        '## 공통 SIZE·DIR 미관측 입력의 보조 결과','',
        '두 시드의 1월 학습과 2월 검증 어디에도 같은 SIZE·DIR 표현이 없는 테스트 표본만 공통으로 남겼다. 시간 포함/제외 모델에 같은 마스크를 적용하며, 이것은 다른 기기·세션·네트워크의 표본이라는 뜻이 아니다. 주결과는 중복·상충을 포함한 월 전체 테스트다.','',
        '| 자료 | 남은 표본 | 제외 F1 | 포함 F1 | 포함−제외 |','|---|---:|---:|---:|---:|']
    for period in periods[1:]:
        a,b=[means[period]['common_size_dir_unseen'][arm] for arm in p['arms']]
        lines.append(f"| {labels[period]} | {a['rows']:,} | {100*a['macro_f1']:.3f}% | {100*b['macro_f1']:.3f}% | {100*(b['macro_f1']-a['macro_f1']):+.3f}%p |")
    lines+=['','![월별·서비스별 비교](comparison.png)','','## 검증 범위와 한계','',
        '학습·검증·두 테스트 달의 원본 ID 교집합이 없고, 1월 정제에 미래 라벨을 사용하지 않았음을 확인했다. 저장한 8개 테스트 예측의 ID·정답을 원자료와 대조하고 정확도·서비스별 P/R/F1·혼동행렬을 scikit-learn으로 독립 재계산했다. CE는 저장된 표본별 음의 로그우도 평균과 대조했다. 테스트 전후 모델 해시·상태가 같았다.','',
        '이번 모델은 4·5월 표본으로 학습하거나 선택하지 않았다. 다만 같은 역사적 코퍼스가 이전 예비실험과 랜덤 분할 개발에 쓰였으므로 연구 전체에서 처음 보는 독립 신규 자료라는 의미는 아니다. 다른 지역·네트워크에서의 강건성 증명도 아니다. 공개 출발 모델은 원래 IPT를 포함해 사전학습됐으며 이번 제외는 미세조정·추론 단계의 제거다.','',
        '기존 랜덤 분할의 시간 제외·1,000개 검증 F1은 83.161%였지만 학습·검증 표본 및 평가 분포가 달라 이 값과 이번 월 전체 테스트의 차이를 순수한 시간 일반화 손실로 계산하지 않는다.','',
        f"새 네 학습의 누적 시간은 {s['training_seconds']:.1f}초, 고정 테스트 평가 루프는 {s['evaluation_seconds']:.1f}초였다.",'',
        '실행 기록: 최초 평가 호출은 테스트 업로드 완료 전 파일 확인에서 종료됐다. 테스트 예측은 실행되지 않았고, 업로드 성공 확인 후 동일한 코드·모델·설정으로 평가를 시작했다. 결과와 체크포인트를 회수한 뒤 Colab 세션을 종료했다.','',
        '[전체 성능 CSV](evaluation/overall.csv) · [서비스별 P/R/F1](evaluation/services.csv) · [시드별 전체 점수](evaluation/per_seed.csv) · [1월/2월 지원량](service_support.csv) · [사전 고정 설정](protocol.json) · [테스트 전 선택 검증](training_verification.json) · [원점수](evaluation/results.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))

def plot(p,means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    periods=['202504','202505','202504_202505_pooled'];fig,(ax,bar)=plt.subplots(1,2,figsize=(14,8))
    x=np.arange(3)
    for arm,color,offset in [('no_ipt','#0d9488',-.18),('with_ipt','#d17b31',.18)]:
        vals=[100*means[t]['full'][arm]['macro_f1'] for t in periods]
        rect=ax.bar(x+offset,vals,.36,color=color,label=arm);ax.bar_label(rect,fmt='%.2f%%',padding=3)
    ax.set_xticks(x,['April','May','Pooled']);ax.set_ylim(0,100);ax.set_ylabel('Test Macro-F1 (%)');ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    a,b=[means[periods[-1]]['full'][arm] for arm in p['arms']]
    d=100*(np.array(b['f1'])-np.array(a['f1']));order=np.argsort(d)
    bar.barh([p['classes'][i].replace('google-','g-') for i in order],d[order],color=['#d17b31' if v>=0 else '#0d9488' for v in d[order]])
    bar.axvline(0,color='#475569',lw=.8);bar.set_xlabel('With IPT minus no IPT: F1 percentage points');bar.set_title('Pooled test, mean of 2 seeds')
    fig.suptitle('Temporal CNN comparison | January train (1,000/service) | February selection | April/May test')
    fig.tight_layout();fig.savefig(HERE/'comparison.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()
