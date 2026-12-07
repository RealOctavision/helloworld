"""Verify four new fits plus two unchanged references and report label curves."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support,log_loss

HERE=Path(__file__).resolve().parent;OUT=HERE/'results';MAIN=HERE.parent


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=json.loads((HERE/'protocol.json').read_text());new=json.loads((OUT/'results.json').read_text())
    assert new['status']=='complete' and new['test_scored'] is False and len(new['new_results'])==4
    for name,digest in p['code_hashes'].items():assert sha(HERE/name)==digest
    for name,digest in p['data_artifacts'].items():assert sha(MAIN/'cnn_bundle'/name)==digest
    assert sha(MAIN/'prepared/manifest.json')==p['split_manifest_sha256']
    assert sha(MAIN/'prepared/label_budgets/manifest.json')==p['label_manifest_sha256']
    assert sha(MAIN/'cnn_bundle/protocol.json')==p['original_model_protocol_sha256']
    env=json.loads((OUT/'environment.json').read_text());assert env==p['reference_environment']
    preflight=json.loads((OUT/'preflight.json').read_text())
    assert preflight['original_2000_batch_order_reproduced'] and preflight['original_schedule_formula_exact_match']
    assert preflight['colab_lr_max_abs_difference']==0
    with np.load(MAIN/'cnn_bundle/validation.npz') as z:val=dict(z)
    assert np.bincount(val['y'],minlength=20).tolist()==[200]*20
    records=list(new['new_results']);histories={};rows=[];service_seed=[]
    for seed in p['seeds']:
        ref=p['reference'][str(seed)];folder=HERE/ref['path']
        for name,digest in ref['artifact_hashes'].items():assert sha(folder/name)==digest
        r=json.loads((folder/'metrics.json').read_text())
        r.update(budget=2000,reused=True,selected_updates=r['selected_epoch']*313,
                 selected_validation_check=r['selected_epoch'],selected_data_passes=r['selected_epoch'],examples_seen=2000000)
        records.append(r)
    assert {(r['seed'],r['budget']) for r in records}=={(s,b) for s in p['seeds'] for b in p['budgets']}
    for r in records:
        seed,budget=r['seed'],r['budget'];is_reused=budget==2000
        folder=HERE/p['reference'][str(seed)]['path'] if is_reused else OUT/f'n{budget}_s{seed}'
        assert r['parameters']==695593 and r['completed_updates']==15650 and r['examples_seen']==2000000
        assert r['initial_state_sha256']==p['reference'][str(seed)]['initial_state_sha256']
        assert r['bn_statistics_unchanged'] and sha(folder/'best.pt')==r['best_sha256']
        assert r['validation_artifact_sha256']==p['data_artifacts']['validation.npz']
        if not is_reused:
            assert json.loads((folder/'metrics.json').read_text())==r
            assert r['protocol_sha256']==sha(HERE/'protocol.json') and r['time_invariance']
            assert r['schedule']==p['schedules'][f'{budget}_s{seed}']
            assert r['train_id_sha256']==p['subsets'][f'{budget}_s{seed}']['id_sha256']
            assert r['train_x_sha256']==p['subsets'][f'{budget}_s{seed}']['x_sha256']
            assert r['parent_train_artifact_sha256']==p['data_artifacts'][f'train_s{seed}.npz']
        h=json.loads((folder/'history.json').read_text());assert len(h)==50
        assert [a['updates'] for a in h]==list(range(313,15651,313))
        best=max(h,key=lambda a:(a['validation_macro_f1'],-a['validation_ce'],-a['updates']))
        assert best['updates']==r['selected_updates']
        assert abs(best['validation_macro_f1']-r['validation']['macro_f1'])<1e-12
        histories[seed,budget]=h
        with np.load(folder/'validation_predictions.npz') as z:pred=dict(z)
        assert np.array_equal(pred['id'],val['id']) and np.array_equal(pred['y'],val['y'])
        logits=pred['logits'].astype('float64');assert logits.shape==(4000,20) and np.isfinite(logits).all()
        labels=logits.argmax(1);precision,recall,f1,support=precision_recall_fscore_support(val['y'],labels,labels=np.arange(20),zero_division=0)
        expected=dict(precision=precision,recall=recall,f1=f1,support=support,confusion=confusion_matrix(val['y'],labels,labels=np.arange(20)),
                      accuracy=accuracy_score(val['y'],labels),macro_precision=precision.mean(),macro_recall=recall.mean(),macro_f1=f1.mean())
        for key,value in expected.items():assert np.allclose(value,r['validation'][key],rtol=0,atol=1e-12),key
        probabilities=np.exp(logits-logits.max(1,keepdims=True));probabilities/=probabilities.sum(1,keepdims=True)
        assert abs(log_loss(val['y'],probabilities,labels=np.arange(20))-r['validation']['ce'])<1e-6
        rows.append(dict(seed=seed,budget=budget,reused=is_reused,selected_updates=r['selected_updates'],
            selected_check=r['selected_validation_check'],selected_data_passes=r['selected_data_passes'],
            final_macro_f1=h[-1]['validation_macro_f1'],elapsed_seconds=r['elapsed_seconds'],
            **{k:r['validation'][k] for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']}))
        for i,name in enumerate(p['classes']):
            service_seed.append(dict(seed=seed,budget=budget,service=name,support=int(support[i]),precision=precision[i],recall=recall[i],f1=f1[i]))
    assert len({r['lr_values_sha256'] for r in records if r['budget']!=2000})==1
    assert len({s['batch_sizes_sha256'] for s in p['schedules'].values()})==1
    assert len({s['lr_multipliers_sha256'] for s in p['schedules'].values()})==1
    means={b:{k:float(np.mean([r['validation'][k] for r in records if r['budget']==b]))
             for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce']} for b in p['budgets']}
    services=[]
    for i,name in enumerate(p['classes']):
        row=dict(service=name,support_per_seed=200)
        for b in p['budgets']:
            for m in ['precision','recall','f1']:row[f'n{b}_{m}']=float(np.mean([r['validation'][m][i] for r in records if r['budget']==b]))
        for a,b in [(200,1000),(1000,2000),(200,2000)]:row[f'delta_{a}_{b}_pp']=100*(row[f'n{b}_f1']-row[f'n{a}_f1'])
        services.append(row)
    delta={f'{a}_{b}':100*(means[b]['macro_f1']-means[a]['macro_f1']) for a,b in [(200,1000),(1000,2000),(200,2000)]}
    cm={b:np.mean([r['validation']['confusion'] for r in records if r['budget']==b],axis=0) for b in p['budgets']}
    pairs=[]
    for i,j in [(14,13),(9,12),(12,18)]:
        pairs.append(dict(services=f'{p["classes"][i]} ↔ {p["classes"][j]}',
                          mean_bidirectional_errors={str(b):float(cm[b][i,j]+cm[b][j,i]) for b in p['budgets']}))
    summary=dict(status='verified',test_scored=False,means=means,macro_f1_delta_pp=delta,
        final_macro_f1={b:float(np.mean([histories[s,b][-1]['validation_macro_f1'] for s in p['seeds']])) for b in p['budgets']},
        service_changes={f'{a}_{b}':dict(improved=sum(r[f'delta_{a}_{b}_pp']>1e-9 for r in services),
             declined=sum(r[f'delta_{a}_{b}_pp']<-1e-9 for r in services),unchanged=sum(abs(r[f'delta_{a}_{b}_pp'])<=1e-9 for r in services)) for a,b in [(200,1000),(1000,2000)]},
        confusion_pairs=pairs,new_training_seconds=sum(r['elapsed_seconds'] for r in records if r['budget']!=2000),
        verification=dict(six_saved_predictions_recomputed=True,existing_2000_artifacts_unchanged=True,
            initial_weights_match=True,fixed_updates_exposures_batch_sizes_and_lr=True,same_50_selection_opportunities=True,
            environment_matches_reference=True,subsets_match_original_rank=True))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    csv_write(OUT/'overall.csv',sorted(rows,key=lambda r:(r['budget'],r['seed'])))
    csv_write(OUT/'service_results.csv',service_seed);csv_write(OUT/'service_comparison.csv',services)
    write_report(p,means,rows,services,summary);plot(p,means,services,histories)
    print(json.dumps(summary,ensure_ascii=False))


def write_report(p,means,rows,services,summary):
    d=summary['macro_f1_delta_pp']
    lines=['# 시간 제외 CNN의 학습 라벨 수 비교','',
        f"2026-11-15 완료. 서비스당 200→1,000개에서 평균 검증 Macro-F1 {d['200_1000']:+.3f}%p, 1,000→2,000개에서 {d['1000_2000']:+.3f}%p 변했다.",'',
        '기존 랜덤 분할·중첩 표본·검증 4,000개·시드 701/702를 그대로 사용했다. 200/1,000개는 Colab에서 네 번 새로 학습했고, 2,000개 두 모델은 기존 결과를 변경 없이 재사용했다. 아래 점수는 같은 검증셋에서 모델을 선택한 개발 성능이며 최종 시험 성능은 아니다.','',
        '| 서비스당 학습 수 | 총 학습 수 | 정확도 | Macro-Precision | Macro-Recall | Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|']
    for b in p['budgets']:
        lines.append(f'| {b:,} | {b*20:,} | '+' | '.join(f'{100*means[b][k]:.3f}%' for k in ['accuracy','macro_precision','macro_recall','macro_f1'])+' |')
    lines+=['','| 학습 수 | 시드 | 선택 F1 | 선택 업데이트 | 선택 시 데이터 순회 수 | 마지막 업데이트 F1 |','|---|---:|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:(r['budget'],r['seed'])):
        lines.append(f"| {r['budget']:,} | {r['seed']} | {100*r['macro_f1']:.3f}% | {r['selected_updates']:,} | {r['selected_data_passes']:g} | {100*r['final_macro_f1']:.3f}% |")
    lines+=['','## 맞춘 조건','',
        '모든 조건에서 같은 695,593파라미터 사전학습 CNN, 시간 채널 0, 초기 가중치, AdamW(lr=1e-4, weight decay=1e-4), FP32/TF32 off, 고정 BatchNorm 통계와 안정화 GeM을 사용했다. 새 런타임의 GPU·Python·Torch·CUDA·NumPy·cesnet-models 버전이 기존 결과와 일치함을 확인했다.','',
        '| 항목 | 200개 | 1,000개 | 2,000개 |','|---|---:|---:|---:|',
        '| 총 업데이트 | 15,650 | 15,650 | 15,650 |',
        '| 처리 표본 수(반복 포함) | 2,000,000 | 2,000,000 | 2,000,000 |',
        '| 전체 데이터 순회 수 | 500 | 100 | 50 |',
        '| 검증·선택 기회 | 50 | 50 | 50 |','',
        '기존 2,000개 조건의 1 epoch를 40,000표본짜리 공통 학습 구간으로 삼았다. 작은 데이터셋은 완전히 섞은 순회 10회 또는 2회를 이어 붙이고, 각 구간에서 128개 배치 312개와 64개 배치 1개로 나눴다. 2,000개 조건은 원래 순회·배치 순서와 정확히 일치한다. 따라서 총 업데이트뿐 아니라 배치 크기 순서와 처리 표본 수도 같다.','',
        'Warmup은 1,565업데이트, 이후 cosine이며, 313업데이트마다 같은 검증셋으로 총 50번 평가한다. Macro-F1 최대, CE 최소, 이른 업데이트 순으로 선택한다. 모든 학습은 정해진 15,650업데이트까지 완료했지만, 보고하는 체크포인트의 선택 업데이트는 조건마다 다를 수 있다. 작은 학습셋을 더 오래 순회하므로 동일 epoch 비교가 아닌 고정 계산량에서의 라벨 예산 비교다.','',
        '200⊂1,000⊂2,000개는 기존 budget_rank 선택을 그대로 복원했고, 200개 ID 집합이 최초 200개 표본과 같은지 확인했다. 새 표본 추출이나 재분할은 하지 않았다. 각 시드는 같은 검증셋을 사용하므로 독립적인 두 데이터 분할의 평균이나 유의성 검정이 아니다.','',
        '## 서비스별 결과','',
        '두 시드 평균이며 각 서비스의 검증 표본은 200개다. 차이는 반올림 전 값으로 계산했다. 전체 Precision·Recall·F1은 아래 CSV에 함께 저장했다.','',
        '| 서비스 | 200개 F1 | 1,000개 F1 | 2,000개 F1 | 200→1,000 | 1,000→2,000 |','|---|---:|---:|---:|---:|---:|']
    for r in services:
        lines.append('| '+r['service']+' | '+' | '.join(f"{100*r[f'n{b}_f1']:.2f}%" for b in p['budgets'])+f" | {r['delta_200_1000_pp']:+.2f}%p | {r['delta_1000_2000_pp']:+.2f}%p |")
    lines+=['','| 주요 오분류 쌍 | 200개 | 1,000개 | 2,000개 |','|---|---:|---:|---:|']
    for r in summary['confusion_pairs']:
        lines.append('| '+r['services']+' | '+' | '.join(f"{r['mean_bidirectional_errors'][str(b)]:g}건" for b in p['budgets'])+' |')
    lines+=['','오분류 건수는 두 방향을 합산한 뒤 시드 평균을 낸 값이다. 같은 검증 표본의 두 모델 평가이므로 독립적인 8,000개 흐름의 결과가 아니다.','',
        '## 이번 결과의 해석','',
        '두 시드 모두 200→1,000→2,000개 순서로 성능이 높아졌다. 200→1,000개에서는 20개 서비스 모두 평균 F1이 올랐고, 1,000→2,000개에서는 16개 상승·3개 동일·Calendar 1개 하락이었다. 동일 업데이트·처리 표본 수에서 얻은 이번 중첩 라벨 예산 비교의 결과다.','',
        '1,000→2,000개에서 Google WWW +5.06%p, Translate +5.06%p, Ads +4.61%p로 이득이 컸다. 반면 Docs는 +0.27%p에 그쳤고 Calendar는 −0.77%p였다. 현재 주조건은 시간 제외 CNN·서비스당 2,000개로 유지한다. 증가 폭은 줄었지만 추가 이득이 남았다. 2,000개 초과 성능을 외삽하거나 낮은 서비스 성능을 첫 30패킷의 정보 한계로 확정하지 않는다.','',
        '![학습량별 성능과 학습 곡선](comparison.png)','','## 확인 범위','',
        '저장한 여섯 예측의 ID·라벨·정확도·서비스별 P/R/F1·혼동행렬·CE를 독립 재계산했다. 기존 2,000개 모델·예측·기록의 해시가 변하지 않았고, 새 학습은 같은 초기 가중치·학습률 일정·배치 크기·검증 횟수를 사용했다. 전체 2000개 학습 ID는 바뀌지 않았으며 부분집합은 기존 순위를 그대로 사용했다.','',
        f"새 네 번의 누적 학습 시간은 {summary['new_training_seconds']:.1f}초다. 기존 2,000개 학습 시간은 이번 비용에 포함하지 않았다.",'',
        '같은 SIZE·DIR 표현이 학습에도 존재하는 검증 표본 수는 아래와 같다. 원 분할은 세 채널 전체 그룹으로 나눴으며, 시간을 제거한 표현의 일치까지 없앤 분할이나 세션·기기 독립성이 증명된 분할은 아니다.','',
        '| 학습 수 | 시드 701 | 시드 702 |','|---|---:|---:|']
    for b in p['budgets']:lines.append(f"| {b:,} | "+' | '.join(str(p['subsets'][f'{b}_s{s}']['no_ipt_identical_validation_rows_present_in_train']) for s in p['seeds'])+' |')
    lines+=['','공개 출발 가중치는 원래 시간 포함으로 사전학습됐고, 이번 모델은 미세조정·추론에서 시간 입력을 제거했다. 최종 시험은 열거나 채점하지 않았다. 이 라벨 곡선만으로 외부 네트워크 강건성이나 데이터의 일반적인 필요량을 확정하지 않는다.','',
        '실행 기록: 최초 원격 사전검사는 Mac/Linux의 math.cos 배율 반올림 차이(최대 1.11e-16, 실제 학습률 차이 1.11e-20)에 대한 해시 검사에서 중단됐다. 모델 업데이트는 없었다. 기존 소스의 학습률 계산식을 같은 Colab 런타임에서 실행해 정확히 대조하도록 수정한 뒤 학습했으며, 학습 계산식·설정·표본은 변경하지 않았다. [진단 기록](preflight_diagnosis.json).','',
        '[요약 JSON](results/summary.json) · [전체 시드별 점수](results/overall.csv) · [20개 서비스 P/R/F1](results/service_comparison.csv) · [시드별 서비스 점수](results/service_results.csv) · [프로토콜](protocol.json) · [실행 환경](results/environment.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))


def plot(p,means,services,histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(18,7),gridspec_kw={'width_ratios':[1,1.4,1.4]})
    colors={200:'#c2623b',1000:'#3b82b0',2000:'#0d9488'}
    ax,heat,curve=axes
    ax.plot(p['budgets'],[100*means[b]['macro_f1'] for b in p['budgets']],'-o',color='#0d9488')
    for b in p['budgets']:
        y=100*means[b]['macro_f1'];ax.annotate(f'{y:.2f}%',(b,y),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set_xticks(p['budgets']);ax.set_xlabel('Training flows per service');ax.set_ylabel('Validation Macro-F1 (%)')
    ax.set_title('Mean of 2 seeds');ax.grid(alpha=.2);ax.margins(x=.15,y=.25)
    values=np.array([[100*r[f'n{b}_f1'] for b in p['budgets']] for r in services])
    im=heat.imshow(values,cmap='YlGnBu',vmin=30,vmax=100,aspect='auto')
    heat.set_xticks(range(3),[str(b) for b in p['budgets']]);heat.set_yticks(range(20),[r['service'].replace('google-','g-') for r in services]);heat.set_title('Per-service F1 (%)')
    for i in range(20):
        for j in range(3):heat.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>75 else '#14263b')
    for b in p['budgets']:
        for seed,style in zip(p['seeds'],['-','--']):
            h=histories[seed,b];curve.plot([r['updates'] for r in h],[100*r['validation_macro_f1'] for r in h],style,color=colors[b],label=f'n={b}, s={seed}',lw=1.3)
    curve.set_xlabel('Optimizer updates');curve.set_ylabel('Validation Macro-F1 (%)');curve.set_title('Same update and selection budget');curve.grid(alpha=.2);curve.legend(fontsize=8)
    fig.suptitle('No-IPT CNN label curve | 15,650 updates and 2,000,000 presentations each | fixed validation set')
    fig.tight_layout();fig.savefig(HERE/'comparison.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
