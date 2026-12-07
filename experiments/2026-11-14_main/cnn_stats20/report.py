"""Verify saved predictions independently and report the paired fusion trial."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support,log_loss

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    protocol=json.loads((HERE/'protocol.json').read_text())
    data=json.loads((OUT/'results.json').read_text())
    assert data['status']=='complete' and data['test_scored'] is False
    results=data['results'];assert len(results)==4
    with np.load(HERE.parent/'cnn_bundle/validation.npz') as z:val=dict(z)
    assert np.bincount(val['y'],minlength=20).tolist()==[200]*20
    for filename,digest in protocol['code_hashes'].items():assert sha(HERE/filename)==digest
    for filename,digest in protocol['data_artifacts'].items():assert sha(HERE.parent/'cnn_bundle'/filename)==digest
    assert sha(HERE.parent/'prepared/manifest.json')==protocol['split_manifest_sha256']
    assert sha(HERE.parent/'prepared/label_budgets/manifest.json')==protocol['label_manifest_sha256']
    keyed={(r['seed'],r['variant']):r for r in results}
    assert set(keyed)=={(s,v) for s in protocol['seeds'] for v in protocol['variants']}
    per_seed=[];per_service_seed=[]
    for r in results:
        folder=OUT/f"{r['variant']}_s{r['seed']}"
        assert json.loads((folder/'metrics.json').read_text())==r
        assert sha(folder/'best.pt')==r['best_sha256']
        assert r['protocol_sha256']==sha(HERE/'protocol.json')
        assert r['parameters']==protocol['parameters'][r['variant']]
        assert r['completed_updates']==15650 and r['time_invariance'] and r['bn_statistics_unchanged']
        assert r['initial_shared_state_sha256']==protocol['original_initial_hashes'][str(r['seed'])]
        assert r['train_artifact_sha256']==protocol['data_artifacts'][f"train_s{r['seed']}.npz"]
        assert r['validation_artifact_sha256']==protocol['data_artifacts']['validation.npz']
        history=json.loads((folder/'history.json').read_text());assert len(history)==50
        best=max(history,key=lambda h:(h['validation_macro_f1'],-h['validation_ce'],-h['epoch']))
        assert best['epoch']==r['selected_epoch']
        assert abs(best['validation_macro_f1']-r['validation']['macro_f1'])<1e-12
        with np.load(folder/'validation_predictions.npz') as z:pred=dict(z)
        assert np.array_equal(pred['id'],val['id']) and np.array_equal(pred['y'],val['y'])
        logits=pred['logits'].astype('float64');assert logits.shape==(4000,20) and np.isfinite(logits).all()
        labels=logits.argmax(1)
        p,rec,f1,support=precision_recall_fscore_support(val['y'],labels,labels=np.arange(20),zero_division=0)
        expected=dict(precision=p,recall=rec,f1=f1,support=support,
            confusion=confusion_matrix(val['y'],labels,labels=np.arange(20)),
            accuracy=accuracy_score(val['y'],labels),macro_precision=p.mean(),macro_recall=rec.mean(),macro_f1=f1.mean())
        for key,value in expected.items():assert np.allclose(value,r['validation'][key],rtol=0,atol=1e-12),key
        probs=np.exp(logits-logits.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
        assert abs(log_loss(val['y'],probs,labels=np.arange(20))-r['validation']['ce'])<1e-6
        per_seed.append(dict(seed=r['seed'],variant=r['variant'],selected_epoch=r['selected_epoch'],
            parameters=r['parameters'],elapsed_seconds=r['elapsed_seconds'],
            **{k:r['validation'][k] for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']}))
        for i,name in enumerate(protocol['classes']):
            per_service_seed.append(dict(seed=r['seed'],variant=r['variant'],service=name,support=int(support[i]),
                                         precision=p[i],recall=rec[i],f1=f1[i]))
    pair_fields=['initial_shared_state_sha256','train_artifact_sha256','validation_artifact_sha256',
                 'standardized_train_stats_sha256','standardized_validation_stats_sha256','batch_order_sha256','completed_updates','scaling']
    for s in protocol['seeds']:
        a,b=[keyed[s,v] for v in protocol['variants']]
        for key in pair_fields:assert a[key]==b[key],key
    means={v:{k:float(np.mean([r['validation'][k] for r in results if r['variant']==v]))
              for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']} for v in protocol['variants']}
    services=[]
    for i,name in enumerate(protocol['classes']):
        row=dict(service=name,support_per_seed=200)
        for metric in ['precision','recall','f1']:
            for v in protocol['variants']:
                row[f'{v}_{metric}']=float(np.mean([r['validation'][metric][i] for r in results if r['variant']==v]))
        row['f1_delta_pp']=100*(row['fusion20_f1']-row['baseline_f1']);services.append(row)
    seed_delta={str(s):100*(keyed[s,'fusion20']['validation']['macro_f1']-keyed[s,'baseline']['validation']['macro_f1']) for s in protocol['seeds']}
    delta=100*(means['fusion20']['macro_f1']-means['baseline']['macro_f1'])
    improved=sum(r['f1_delta_pp']>1e-9 for r in services);declined=sum(r['f1_delta_pp']<-1e-9 for r in services)
    old=json.loads((HERE.parent/'cnn_development/results.json').read_text())
    previous=[r for r in old['results'] if r['arm']=='no_ipt']
    history_delta={str(s):100*(keyed[s,'baseline']['validation']['macro_f1']-next(r for r in previous if r['seed']==s)['validation']['macro_f1']) for s in protocol['seeds']}
    if all(d>0 for d in seed_delta.values()):
        decision='두 시드 모두 통계 결합의 검증 이득이 관측됐다. 시간 제외 CNN+통계20을 다음 시간 분할 검증의 우선 후보로 두고, 기존 CNN을 비교군으로 유지한다. 최종 시험 및 외부 환경에서의 우위는 아직 확인하지 않았다.'
    elif all(d<=0 for d in seed_delta.values()):
        decision='이번 단순 선형 결합에서는 두 시드 모두 이득을 확인하지 못했다. 기존 시간 제외 CNN을 주력으로 유지하고, 이번 통계 결합을 개선안으로 채택하지 않는다. 다른 결합 구조까지 불가능하다는 뜻은 아니다.'
    else:
        decision='통계 결합의 효과가 시드별로 엇갈렸다. 이번 결과만으로 주력 모델을 교체하지 않고 기존 시간 제외 CNN을 유지한다. 평균 변화와 서비스별 손익은 후보 비교의 근거로 남긴다.'
    summary=dict(status='verified',test_scored=False,means=means,macro_f1_delta_pp=delta,
        seed_delta_pp=seed_delta,services_improved=improved,services_declined=declined,services_unchanged=20-improved-declined,
        historical_baseline_delta_pp=history_delta,decision=decision,
        training_seconds=sum(r['elapsed_seconds'] for r in results),
        verification=dict(independent_sklearn_metrics=True,prediction_ids_equal=True,
            model_and_source_hashes_match=True,paired_controls_match=True,selected_epochs_verified=True))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    save_csv(OUT/'overall.csv',per_seed);save_csv(OUT/'service_results.csv',per_service_seed);save_csv(OUT/'service_comparison.csv',services)
    lines=['# 시간 제외 CNN + 비시간 통계20 결합 비교','',
        f'2026-11-14 완료. **CNN 대비 평균 Macro-F1 변화는 {delta:+.3f}%p**다. '+decision,'',
        '서비스당 학습 2,000개(총 40,000개), 검증 200개(총 4,000개), 기존 랜덤 분할과 학습 시드 701/702를 그대로 사용했다. 모든 수치는 모델 선택에 사용한 고정 검증 결과이며 최종 시험 점수가 아니다. 두 시드는 서로 독립적인 데이터 분할이 아니다.','',
        '| 모델 | 정확도 | Macro-Precision | Macro-Recall | Macro-F1 |','|---|---:|---:|---:|---:|']
    labels={'baseline':'시간 제외 CNN','fusion20':'시간 제외 CNN + 통계20'}
    for v in protocol['variants']:
        lines.append('| '+labels[v]+' | '+' | '.join(f'{100*means[v][k]:.3f}%' for k in ['accuracy','macro_precision','macro_recall','macro_f1'])+' |')
    lines+=['','| 시드 | CNN F1 | 결합 F1 | 변화 | 선택 epoch(CNN/결합) |','|---|---:|---:|---:|---:|']
    for s in protocol['seeds']:
        a,b=[keyed[s,v] for v in protocol['variants']]
        lines.append(f"| {s} | {100*a['validation']['macro_f1']:.3f}% | {100*b['validation']['macro_f1']:.3f}% | {seed_delta[str(s)]:+.3f}%p | {a['selected_epoch']}/{b['selected_epoch']} |")
    lines+=['','## 비교한 방법과 통제 조건','',
        '기존 CNN의 448차원 표현에 통계 20개를 결합해 하나의 선형 분류층으로 처리한다. 구현은 `CNN logits + W_stats × standardized_stats`이며, 468차원 벡터를 연결한 선형 분류와 수학적으로 같다. 별도 통계 MLP나 앙상블을 추가하지 않았다. 통계 가중치를 0으로 초기화해 두 군의 시작 예측을 정확히 맞춘 뒤 CNN과 통계 가중치를 함께 학습했다.','',
        '통계20은 첫 최대 30패킷의 패킷 수·총 바이트 수(log1p), 역방향 패킷·바이트 비율 2개, 방향별 패킷 크기 히스토그램 8칸씩 16개다. 시간 통계와 전체 흐름의 나머지 패킷은 사용하지 않는다. 히스토그램 경계는 16/32/64/128/256/512/1024바이트이며, 방향별 패킷 수로 나눈 비율이다. 크기는 기존 전처리의 1~1500바이트 제한값이다. 평균·표준편차는 각 시드의 학습 40,000개로만 계산해 검증에 적용했다.','',
        '기존 시간 제외 CNN도 같은 Colab 런타임에서 다시 학습해 직접 비교했다. 두 군 모두 동일 공개 사전학습 가중치·새 CNN 분류층 초기값·훈련 표본·배치 순서·50 epoch·15,650 업데이트를 사용했다. AdamW(lr=1e-4, weight decay=1e-4), batch 128, 5 epoch warmup+cosine, FP32/TF32 off, 고정 BatchNorm 통계와 안정화 GeM도 동일하다. 검증 Macro-F1 최대, CE 최소, 이른 epoch 순으로 모델을 선택했다.','',
        'CNN은 695,593개, 결합 모델은 695,993개 파라미터로 400개(+0.0575%) 늘었다. 통계 계산 비용도 추가되므로 파라미터 증가만으로 추론 비용이 같다고 판단하지 않는다. 별도 지연 벤치마크는 수행하지 않았다.','',
        f"네 학습의 누적 측정 시간은 {summary['training_seconds']:.1f}초다. 이전 CNN 결과와 이번 재학습 CNN의 시드별 F1 차이는 "+', '.join(f'{s}: {d:+.6f}%p' for s,d in history_delta.items())+'다.','',
        '## 서비스별 결과','',
        f'두 학습 시드의 지표를 평균했다. 서비스별 검증 표본은 각 200개이며, F1은 {improved}개 서비스에서 상승, {declined}개에서 하락, {20-improved-declined}개에서 같았다.','',
        '| 서비스 | CNN P | 결합 P | CNN R | 결합 R | CNN F1 | 결합 F1 | F1 변화 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in services:
        values=[100*row[f'{v}_{m}'] for m in ['precision','recall','f1'] for v in protocol['variants']]
        lines.append('| '+row['service']+' | '+' | '.join(f'{v:.2f}%' for v in values)+f" | {row['f1_delta_pp']:+.2f}%p |")
    lines+=['','![서비스별 성능 변화와 학습 곡선](comparison.png)','','## 확인 범위와 기록','',
        '저장한 네 예측의 ID·라벨을 검증 자료와 대조했고, 정확도·서비스별 P/R/F1·혼동행렬·CE를 scikit-learn으로 재계산했다. 기존 자료·코드·모델 해시, 시드 내 공통 초기 가중치·표본·정규화·배치 순서·업데이트 수, 50 epoch 중 선택 규칙이 모두 일치한다.','',
        '시간 채널을 바꿔도 통계20과 두 모델 출력이 변하지 않는 검사를 통과했다. 이번에는 추가적인 전체 시간 노이즈 평가를 반복하지 않았다. 시간 입력 불변성은 실제 다른 네트워크에서도 크기·방향 분포가 같거나 분류 성능이 유지된다는 증거가 아니다. 공개 출발점은 원래 시간 포함으로 사전학습됐고, 미세조정·추론 시 시간 관측을 제거한 비교다.','',
        '기존 세 채널 입력 그룹 분할을 그대로 썼다. 시간을 제거한 SIZE·DIR 표현이 학습과 같은 검증 표본은 시드별 73/75개이며, 동일 세션·기기 단위 분리가 증명된 자료는 아니다. 결합 통계는 같은 SIZE·DIR에서 결정되므로 이 겹침을 새로 해소하지 않는다. 최종 시험 자료는 열거나 채점하지 않았다.','',
        '[전체 요약](results/summary.json) · [시드별 점수](results/overall.csv) · [서비스별 평균 CSV](results/service_comparison.csv) · [시드별 서비스 CSV](results/service_results.csv) · [프로토콜](protocol.json) · [실행 환경](results/environment.json) · [업로드 범위](transfer.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    plot(results,services,protocol)
    print(json.dumps(summary,ensure_ascii=False))

def plot(results,services,protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,curve)=plt.subplots(1,2,figsize=(14,8),gridspec_kw={'width_ratios':[1,1.2]})
    ordered=sorted(services,key=lambda r:r['f1_delta_pp'])
    d=[r['f1_delta_pp'] for r in ordered]
    ax.barh([r['service'].replace('google-','g-') for r in ordered],d,color=['#0d9488' if v>=0 else '#e05a47' for v in d])
    ax.axvline(0,color='#334155',lw=.8);ax.set_xlabel('Fusion minus CNN: F1 percentage points')
    ax.set_title('Per-service change (mean of 2 seeds)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    for seed,style in zip(protocol['seeds'],['-','--']):
        for variant,color in [('baseline','#64748b'),('fusion20','#0d9488')]:
            h=json.loads((OUT/f'{variant}_s{seed}/history.json').read_text())
            curve.plot([r['epoch'] for r in h],[100*r['validation_macro_f1'] for r in h],style,color=color,label=f'{variant} / {seed}')
    curve.set_xlabel('Epoch');curve.set_ylabel('Validation Macro-F1 (%)');curve.set_title('Matched training schedules')
    curve.grid(alpha=.2);curve.legend();fig.suptitle('No-IPT CNN vs CNN + first-30 non-temporal statistics\n2,000 training flows/service; same 4,000 validation flows')
    fig.tight_layout();fig.savefig(HERE/'comparison.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()
