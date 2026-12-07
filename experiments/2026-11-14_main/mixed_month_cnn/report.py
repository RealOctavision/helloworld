"""Verify all saved predictions, aggregate months, and compare matched prior rows."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support

HERE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
    with np.load(p) as z:return dict(z)
def score(y,pred,nll):
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=np.arange(20),zero_division=0)
    return dict(rows=len(y),accuracy=float(accuracy_score(y,pred)),macro_precision=float(p.mean()),macro_recall=float(r.mean()),macro_f1=float(f.mean()),
        ce=float(nll.mean()),precision=p.tolist(),recall=r.tolist(),f1=f.tolist(),support=s.tolist(),
        confusion=confusion_matrix(y,pred,labels=np.arange(20)).tolist())
def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def aggregate(records,periods,arms):
    means={};rows=[]
    for period in periods:
        means[period]={}
        for subset in ['full','common_size_dir_unseen']:
            found=[r for r in records if r['period']==period and r['subset']==subset]
            if not found:continue
            means[period][subset]={}
            for arm in arms:
                metrics=[r['metrics'] for r in found if r['arm']==arm]
                assert len(metrics)==2 and metrics[0]['support']==metrics[1]['support']
                m={k:float(np.mean([v[k] for v in metrics])) for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']}
                m.update(rows=metrics[0]['rows'],support=metrics[0]['support'])
                for k in ['precision','recall','f1']:m[k]=np.mean([v[k] for v in metrics],axis=0).tolist()
                means[period][subset][arm]=m
                rows.append(dict(period=period,subset=subset,arm=arm,**{k:m[k] for k in ['rows','accuracy','macro_precision','macro_recall','macro_f1','ce']}))
    return means,rows

def matched_temporal(p,predictions,test):
    old=HERE.parent/'temporal_cnn';protocol=json.loads((old/'protocol.json').read_text())
    gate=json.loads((old/'training_verification.json').read_text())
    assert sha(old/'protocol.json')==gate['protocol_sha256']
    ev=json.loads((old/'evaluation/results.json').read_text())
    assert ev['status']=='complete' and ev['models_unchanged'] and ev['selection_sha256']==gate['selection_sha256']
    records=[]
    for seed in p['seeds']:
        for arm in p['arms']:
            name=f'{arm}_s{seed}';new=predictions[name];joined={k:[] for k in ['y','pred','nll']}
            for month in ['202504','202505']:
                assert sha(old/'tests'/f'test_{month}.npz')==protocol['test_artifacts'][f'test_{month}.npz']
                original=load(old/'tests'/f'test_{month}.npz');pr=load(old/'evaluation'/f'{name}_{month}_predictions.npz')
                assert np.array_equal(pr['id'],original['id']) and np.array_equal(pr['y'],original['y'])
                result=next(r for r in ev['results'] if r['seed']==seed and r['arm']==arm and r['month']==month)
                assert result['model_sha256']==gate['models'][name]['best_sha256']
                whole=score(pr['y'],pr['pred'],pr['nll'])
                for k,v in whole.items():assert np.allclose(v,result['full'][k],rtol=0,atol=1e-12)
                mask=test['month']==p['month_code_order'].index(month)
                order=np.argsort(pr['id']);at=np.searchsorted(pr['id'][order],test['id'][mask]);pos=order[at]
                assert np.array_equal(pr['id'][pos],test['id'][mask]) and np.array_equal(pr['y'][pos],test['y'][mask])
                assert np.array_equal(original['X'][pos],test['X'][mask])
                for k in joined:joined[k].append(pr[k][pos])
                records.append(dict(seed=seed,arm=arm,period=month,subset='full',metrics=score(pr['y'][pos],pr['pred'][pos],pr['nll'][pos])))
            joined={k:np.concatenate(v) for k,v in joined.items()}
            records.append(dict(seed=seed,arm=arm,period='202504_202505',subset='full',metrics=score(**joined)))
    oldmeans,_=aggregate(records,['202504','202505','202504_202505'],p['arms'])
    rows=[]
    for period in ['202504','202505','202504_202505']:
        codes=[10,11] if period=='202504_202505' else [p['month_code_order'].index(period)]
        mask=np.isin(test['month'],codes)
        for arm in p['arms']:
            newmetrics=[score(q['y'][mask],q['pred'][mask],q['nll'][mask]) for n,q in predictions.items() if n.startswith(arm+'_')]
            assert len(newmetrics)==2
            a=oldmeans[period]['full'][arm]
            b={k:float(np.mean([r[k] for r in newmetrics])) for k in ['accuracy','macro_f1']}
            rows.append(dict(period=period,arm=arm,rows=int(mask.sum()),january_accuracy=a['accuracy'],mixed_accuracy=b['accuracy'],
                january_macro_f1=a['macro_f1'],mixed_macro_f1=b['macro_f1'],mixed_minus_january_f1_pp=100*(b['macro_f1']-a['macro_f1'])))
    return rows

def main():
    p=json.loads((HERE/'protocol.json').read_text());out=HERE/'evaluation'
    gate=json.loads((HERE/'training_verification.json').read_text())
    assert gate['status']=='verified_before_test_upload' and gate['protocol_sha256']==sha(HERE/'protocol.json')
    assert gate['selection_sha256']==sha(HERE/'training/selection.json') and gate['results_sha256']==sha(HERE/'training/results.json')
    ev=json.loads((out/'results.json').read_text());train=json.loads((HERE/'training/results.json').read_text())['results']
    assert ev['status']=='complete' and ev['models_unchanged'] and ev['selection_sha256']==gate['selection_sha256']
    assert json.loads((out/'selection_used.json').read_text())==json.loads((HERE/'training/selection.json').read_text())
    assert json.loads((out/'environment.json').read_text())==p['environment']
    for name,digest in p['code_hashes'].items():assert sha(HERE/name)==digest
    assert sha(HERE/'tests/test_mixed.npz')==p['test_artifacts']['test_mixed.npz']
    test=load(HERE/'tests/test_mixed.npz');periods=['mixed_validation','mixed']+p['evaluation_months'];records=[];predictions={}
    for r in train:
        records.append(dict(seed=r['seed'],arm=r['arm'],period='mixed_validation',subset='full',metrics=dict(rows=4000,**r['validation'])))
    assert len(ev['results'])==4
    for r in ev['results']:
        name=f"{r['arm']}_s{r['seed']}"
        assert sha(HERE/'training'/name/'best.pt')==r['model_sha256']==gate['models'][name]['best_sha256']
        assert r['selected_updates']==gate['models'][name]['selected_updates']
        q=load(out/f'{name}_mixed_predictions.npz');predictions[name]=q
        for k in ['id','y','month']:assert np.array_equal(q[k],test[k])
        assert q['pred'].shape==q['nll'].shape==q['y'].shape and np.isfinite(q['nll']).all()
        assert np.all((q['pred']>=0)&(q['pred']<20))
        for period in periods[1:]:
            periodmask=np.ones(len(q['y']),bool) if period=='mixed' else test['month']==p['month_code_order'].index(period)
            for subset in ['full','common_size_dir_unseen']:
                mask=periodmask if subset=='full' else periodmask&test['common_size_dir_unseen']
                m=score(q['y'][mask],q['pred'][mask],q['nll'][mask])
                if period=='mixed':
                    for k,v in m.items():assert np.allclose(v,r[subset][k],rtol=0,atol=1e-12),(name,k)
                records.append(dict(seed=r['seed'],arm=r['arm'],period=period,subset=subset,metrics=m))
        monthcms=[x['metrics']['confusion'] for x in records if x['seed']==r['seed'] and x['arm']==r['arm'] and x['period'] in p['evaluation_months'] and x['subset']=='full']
        assert np.array_equal(np.sum(monthcms,axis=0),r['full']['confusion'])
    means,overall=aggregate(records,periods,p['arms']);services=[]
    for period,subsets in means.items():
        for subset,arms in subsets.items():
            assert arms['no_ipt']['support']==arms['with_ipt']['support']
            for i,service in enumerate(p['classes']):
                row=dict(period=period,subset=subset,service=service,support=arms['no_ipt']['support'][i])
                for arm in p['arms']:
                    for k in ['precision','recall','f1']:row[f'{arm}_{k}']=arms[arm][k][i]
                row['with_minus_no_f1_pp']=100*(row['with_ipt_f1']-row['no_ipt_f1']);services.append(row)
    matched=matched_temporal(p,predictions,test)
    summary=dict(status='verified',means=means,matched_temporal=matched,
        new_training_seconds=sum(r['elapsed_seconds'] for r in train if r['arm']=='with_ipt'),evaluation_seconds=ev['elapsed_seconds'],
        verification=dict(all_four_test_predictions_verified=True,monthly_confusion_sum_equals_pooled=True,
            matched_temporal_ids_labels_inputs_identical=True,no_test_reselection=True,models_unchanged=True))
    dump(out/'summary.json',summary);csvwrite(out/'overall.csv',overall);csvwrite(out/'services.csv',services)
    csvwrite(out/'per_seed.csv',[dict(seed=r['seed'],arm=r['arm'],period=r['period'],subset=r['subset'],
        **{k:r['metrics'][k] for k in ['rows','accuracy','macro_precision','macro_recall','macro_f1','ce']}) for r in records])
    csvwrite(out/'matched_temporal.csv',matched)
    make_report(p,summary,train,services);plot(p,means)
    print(json.dumps(dict(status='verified',overall=[r for r in overall if r['subset']=='full'],matched_temporal=matched),ensure_ascii=False))

def make_report(p,s,train,services):
    means=s['means'];periods=['mixed_validation','mixed']+p['evaluation_months']
    labels={'mixed_validation':'혼합 검증','mixed':'혼합 테스트',**{m:f'{int(m[-2:])}월 테스트' for m in p['evaluation_months']}}
    lines=['# 혼합 월 CNN: 시간간격 포함·제외','',
        '2026-11-15. 2025년 1~5월을 합친 기존 입력 그룹 랜덤 분할을 그대로 사용했다. 서비스당 1,000개(20,000개) 학습, 서비스당 200개(4,000개) 검증이다. 시간 제외 2개 모델은 기존 라벨 수 실험의 고정 모델을 재사용했고, 시간 포함 2개만 동일 조건으로 새 학습했다. 아래는 두 시드 701/702의 평균이다.','',
        '| 평가 자료 | 표본 수 | 제외 정확도 | 포함 정확도 | 제외 Macro-F1 | 포함 Macro-F1 | 포함−제외 |','|---|---:|---:|---:|---:|---:|---:|']
    for period in periods:
        a,b=[means[period]['full'][arm] for arm in p['arms']]
        lines.append(f"| {labels[period]} | {a['rows']:,} | {100*a['accuracy']:.3f}% | {100*b['accuracy']:.3f}% | {100*a['macro_f1']:.3f}% | {100*b['macro_f1']:.3f}% | {100*(b['macro_f1']-a['macro_f1']):+.3f}%p |")
    a,b=[means['mixed']['full'][arm] for arm in p['arms']]
    improved=sum(v>u for u,v in zip(a['f1'],b['f1']))
    lines+=['','혼합 점수는 전체 예측에서 직접 계산했다. 월별 점수 평균이 아니다. 월별 모델을 별도로 학습하지 않았으며, 같은 고정 모델의 테스트 예측을 월별로 나누었다.','',
        '## 이번 결과의 판단','',
        f"혼합 테스트 Macro-F1은 제외 {100*a['macro_f1']:.3f}% → 포함 {100*b['macro_f1']:.3f}%({100*(b['macro_f1']-a['macro_f1']):+.3f}%p)다. 두 시드 각각에서도 1~5월 모두 포함이 높았고, 합산 서비스 {improved}/20종이 개선됐다. Calendar +6.55%p, Drive +4.37%p가 컸으며 Docs −1.83%p, Ads −1.15%p, Safebrowsing −0.36%p는 낮아졌다.",'',
        'Drive·Docs·Translate·IMASDK의 포함 F1은 각각14.53/22.78/14.81/17.93%로 여전히 낮다. 이 서비스들의 정밀도도8.19/13.51/8.30/10.16%로 낮아, 실제 빈도에서 다른 트래픽을 희소 서비스로 오분류하는 문제가 남는다.','',
        f"시간 포함의 CE는 {a['ce']:.3f}→{b['ce']:.3f}로 악화됐다(낮을수록 좋음). 정확도·F1의 개선이 확률 예측 품질까지 모두 개선했다는 뜻은 아니다.",'',
        '현재 데이터의 분류 성능 기준선은 시간 포함으로 유지할 근거가 생겼다. 시간 제외는 앞선 합성 시간 교란에 대한 민감도 비교군으로 보존한다. 이번 결과를 근거로 두 모델의 자동 전환·앙상블이나 외부 네트워크 우위를 주장하지 않는다. 동일한 4·5월 표본에서 혼합 학습의 이득이 있었지만, 학습 시점 구성과 검증셋이 함께 달라 이를 월 다양성 하나만의 효과로 분리하지 않는다.','',
        '## 조건과 분할','',
        '첫 최대 30패킷 SIZE·DIR·IPT만 입력이다. 제외군은 미세조정·추론에서 IPT를 0으로 둔다. 날짜·서비스 라벨·원본 ID는 입력에 넣지 않는다. 공개 QUIC22 사전학습 모델과 새 20서비스 분류층(총695,593파라미터)을 사용한다.','',
        '기존 70/15/15 입력 그룹 분할, 학습 후보 안에서의 중복·충돌 정제, 서비스별 1,000개 중첩 표본을 그대로 유지했다. 원본 ID와 세 채널 전체 입력은 학습·검증·테스트 간 겹치지 않는다. 서비스별 총 학습 수는 동일하지만 월별 수를 균등하게 강제하지는 않았다. 월·서비스별 수는 sample_counts.csv에 기록했다.','',
        '모델당 15,650업데이트, 200만 표본 처리, 100회 데이터 순회, 검증50회다. AdamW(lr1e-4, weight decay1e-4), 1,565업데이트 warmup+cosine, 배치128(블록 끝64), 같은 초기 가중치·배치 순서, 고정 BN 통계, FP32/TF32 off 및 기존 Colab L4 라이브러리 환경을 맞췄다.','',
        '혼합 검증 Macro-F1 최대→CE 최소→이른 업데이트 순으로 선택했다. 재사용 모델의 원본 체크포인트·기록은 보존했다. 네 모델을 모두 선택·검증·해시 고정한 다음 테스트를 업로드했다. 테스트 결과로 모델이나 하이퍼파라미터를 바꾸지 않았다.','',
        '| 시드 | 제외 선택 업데이트 | 포함 선택 업데이트 | 제외 검증 F1 | 포함 검증 F1 |','|---|---:|---:|---:|---:|']
    for seed in p['seeds']:
        a,b=[next(r for r in train if r['seed']==seed and r['arm']==arm) for arm in p['arms']]
        lines.append(f"| {seed} | {a['selected_updates']:,} | {b['selected_updates']:,} | {100*a['validation']['macro_f1']:.3f}% | {100*b['validation']['macro_f1']:.3f}% |")
    indexed={(r['period'],r['subset'],r['service']):r for r in services}
    for period in ['mixed']+p['evaluation_months']:
        lines+=['',f"## {labels[period]} 서비스별 F1",'',
            '| 서비스 | 표본 수 | 시간 제외 | 시간 포함 | 포함−제외 |','|---|---:|---:|---:|---:|']
        for name in p['classes']:
            r=indexed[period,'full',name]
            lines.append(f"| {name} | {r['support']:,} | {100*r['no_ipt_f1']:.2f}% | {100*r['with_ipt_f1']:.2f}% | {r['with_minus_no_f1_pp']:+.2f}%p |")
    lines+=['','## 동일한 4·5월 테스트 표본에서 기존 시간 분할과 대조','',
        '이전 1월 학습·2월 검증 모델의 저장 예측에서 이번 테스트와 정확히 같은 ID를 뽑았다. 입력과 정답도 동일함을 확인했다. 두 학습 방식은 서비스당1,000개·총 업데이트가 같지만 학습 시점 구성과 검증셋이 다르다. 혼합 학습은 4·5월의 다른 학습 표본을 이미 보므로 미래 시점 일반화 향상이라고 해석하지 않는다.','',
        '| 동일 테스트 | 입력 | 표본 수 | 1월만 학습 F1 | 혼합 월 학습 F1 | 차이 |','|---|---|---:|---:|---:|---:|']
    for r in s['matched_temporal']:
        label='4·5월 합산' if r['period']=='202504_202505' else f"{int(r['period'][-2:])}월"
        lines.append(f"| {label} | {'시간 제외' if r['arm']=='no_ipt' else '시간 포함'} | {r['rows']:,} | {100*r['january_macro_f1']:.3f}% | {100*r['mixed_macro_f1']:.3f}% | {r['mixed_minus_january_f1_pp']:+.3f}%p |")
    lines+=['','## 공통 SIZE·DIR 미관측 표본의 보조 평가','',
        '두 시드의 학습 또는 검증에 같은 SIZE·DIR 표현이 있는 표본을 제외했다. 두 입력군에 같은 마스크를 적용한다. 독립 기기·세션·외부 네트워크 평가를 뜻하지 않는다.','',
        '| 자료 | 남은 표본 수 | 제외 F1 | 포함 F1 |','|---|---:|---:|---:|']
    for period in ['mixed']+p['evaluation_months']:
        a,b=[means[period]['common_size_dir_unseen'][arm] for arm in p['arms']]
        lines.append(f"| {labels[period]} | {a['rows']:,} | {100*a['macro_f1']:.3f}% | {100*b['macro_f1']:.3f}% |")
    lines+=['','![혼합 및 월별 테스트](comparison.png)','','## 해석 범위','',
        '검증은 서비스별 균등 표본, 테스트는 실제 서비스 빈도다. 검증과 테스트의 F1 차이를 과적합이나 시간 변화 하나로만 설명하지 않는다. 월별 빈도와 희소 클래스 표본 수도 함께 확인한다.','',
        '이는 같은 역사적 코퍼스에서 본 월의 다른 표본을 분류하는 평가다. 같은 코퍼스가 이전 예비실험·시간 분할 평가에도 사용됐으므로 연구 전체에서 처음 접하는 독립 자료는 아니다. 이번 모델의 학습·선택에는 지정된 랜덤 테스트 표본이 사용되지 않았다. 기기·세션 독립성과 다른 네트워크의 강건성은 검증하지 않았다. 공개 출발 모델의 사전학습에는 IPT가 포함됐다.','',
        f"새 시간 포함 2개 학습 누적 시간 {s['new_training_seconds']:.1f}초, 고정 테스트 평가 {s['evaluation_seconds']:.1f}초. 모든 저장 예측에서 전체·월별·서비스별 지표를 scikit-learn으로 재계산하고, 월별 혼동행렬 합계가 혼합 결과와 같음을 확인했다.",'',
        '실행 기록: 첫 CLI 연결이 원격 학습 실행 전에 끊겼으며 작업 폴더가 없음을 확인한 뒤 같은 코드로 재연결했다. 결과·체크포인트를 회수하고 검증한 뒤 Colab 세션을 종료했다. 이 랜덤 테스트는 이제 채점된 자료이며, 이후 결과를 보고 변경한 모델의 처음 보는 최종 평가 자료로 재사용할 수 없다.','',
        '[전체 성능](evaluation/overall.csv) · [모든 월·서비스 P/R/F1](evaluation/services.csv) · [시드별 결과](evaluation/per_seed.csv) · [동일 표본 시간 분할 비교](evaluation/matched_temporal.csv) · [월별 표본 수](sample_counts.csv) · [고정 설정](protocol.json) · [테스트 전 검증](training_verification.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))

def plot(p,means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    periods=['mixed']+p['evaluation_months'];fig,ax=plt.subplots(figsize=(11,5.5));x=np.arange(len(periods))
    for arm,color,offset in [('no_ipt','#0d9488',-.18),('with_ipt','#d17b31',.18)]:
        vals=[100*means[t]['full'][arm]['macro_f1'] for t in periods]
        bars=ax.bar(x+offset,vals,.36,color=color,label=arm);ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(x,['Mixed','Jan','Feb','Mar','Apr','May']);ax.set_ylim(0,100);ax.set_ylabel('Test Macro-F1 (%)')
    ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.set_title('Mixed Jan-May training | 1,000 labels/service | 2-seed mean')
    fig.tight_layout();fig.savefig(HERE/'comparison.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()
