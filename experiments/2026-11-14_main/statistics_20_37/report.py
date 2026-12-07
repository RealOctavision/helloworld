"""Check predictions independently and present paired clean/stressed results."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent
LABELS={'clean':'원본','scale_0.25':'0.25배','scale_0.5':'0.5배','scale_2':'2배','scale_4':'4배',
        'jitter_1ms':'노이즈 σ=1ms','jitter_5ms':'노이즈 σ=5ms','jitter_10ms':'노이즈 σ=10ms'}


def main():
    out=HERE/'results';result=json.loads((out/'results.json').read_text())
    protocol=json.loads((HERE/'protocol.json').read_text());groups=list(LABELS)
    assert result['status']=='complete' and not result['test_scored'] and result['model_state_unchanged']
    assert result['same_perturbed_inputs_as_cnn'] and result['no_ipt_features_and_probabilities_unchanged']
    digest=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    env=json.loads((out/'environment.json').read_text());assert env['protocol_sha256']==digest(HERE/'protocol.json')
    assert protocol['code_hashes']['runner']==digest(HERE/'run.py')
    for fit in result['fits']:
        folder=out/f"{fit['arm']}_s{fit['seed']}"
        assert digest(folder/'best.txt')==fit['model_sha256']
        expected=next(r for r in result['records'] if r['condition']=='clean' and r['arm']==fit['arm'] and r['seed']==fit['seed'])
        assert expected['metrics']==fit['validation']
    with np.load(out/'predictions.npz') as z:predictions=dict(z)
    with np.load(MAIN/'cnn_bundle/validation.npz') as z:val=dict(z)
    assert np.array_equal(predictions['id'],val['id']) and np.array_equal(predictions['y'],val['y'])
    expected={c['name']+f'__{a}_s{s}' for c in protocol['conditions'] for a in protocol['arms'] for s in protocol['seeds']}
    assert set(predictions['run_names'])==expected and len(result['records'])==len(expected)==56
    lookup={n:i for i,n in enumerate(predictions['run_names'])};seen=set()
    for r in result['records']:
        key=r['condition']+f"__{r['arm']}_s{r['seed']}";assert key not in seen;seen.add(key)
        idx=lookup[key];pred=predictions['pred'][idx]
        p,recall,f1,support=precision_recall_fscore_support(val['y'],pred,labels=np.arange(20),zero_division=0)
        values=dict(precision=p,recall=recall,f1=f1,support=support,
                    confusion=confusion_matrix(val['y'],pred,labels=np.arange(20)),
                    accuracy=np.mean(pred==val['y']),macro_f1=f1.mean(),macro_precision=p.mean(),macro_recall=recall.mean(),
                    ce=-predictions['gt_log_probability'][idx].mean())
        for k,v in values.items():assert np.allclose(v,r['metrics'][k],rtol=0,atol=1e-12),k
        baseline=predictions['pred'][lookup[f"clean__{r['arm']}_s{r['seed']}"]]
        assert np.isclose(np.mean(pred!=baseline),r['changed_prediction_fraction'],rtol=0,atol=1e-12)
        if r['arm']=='no_ipt':assert np.array_equal(pred,baseline) and r['max_probability_change']==0
    grouped={}
    for group in groups:
        grouped[group]={}
        for arm in protocol['arms']:
            rows=[r for r in result['records'] if r['group']==group and r['arm']==arm]
            assert len(rows)==(6 if group.startswith('jitter') else 2)
            grouped[group][arm]={k:np.mean([r['metrics'][k] for r in rows],axis=0).tolist()
                for k in ['accuracy','macro_precision','macro_recall','macro_f1','ce','precision','recall','f1']}
            grouped[group][arm]['seed_f1']={str(s):float(np.mean([r['metrics']['macro_f1'] for r in rows if r['seed']==s])) for s in protocol['seeds']}
    with (out/'overall.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition','arm','accuracy','macro_precision','macro_recall','macro_f1','f1_change_pp','seed701_f1','seed702_f1'])
        for group in groups:
            for arm in protocol['arms']:
                m=grouped[group][arm]
                w.writerow([group,arm]+[m[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']]+[
                    100*(m['macro_f1']-grouped['clean'][arm]['macro_f1']),m['seed_f1']['701'],m['seed_f1']['702']])
    with (out/'services.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition','arm','service','support','precision','recall','f1','f1_change_pp'])
        for group in groups:
            for arm in protocol['arms']:
                m=grouped[group][arm]
                for i,name in enumerate(protocol['classes']):
                    w.writerow([group,arm,name,200,m['precision'][i],m['recall'][i],m['f1'][i],
                                100*(m['f1'][i]-grouped['clean'][arm]['f1'][i])])
    cnn=json.loads((MAIN/'ipt_stress/results/summary.json').read_text())['groups']
    old=json.loads((MAIN/'statistics_development/results.json').read_text())['results']
    method_clean={}
    for method,rows in [('Stats10/16',old)]:
        method_clean[method]={a:float(np.mean([r['validation']['macro_f1'] for r in rows if r['arm']==a])) for a in protocol['arms']}
    method_clean['Stats20/37']={a:grouped['clean'][a]['macro_f1'] for a in protocol['arms']}
    method_clean['CNN']={a:cnn['clean'][a]['macro_f1'] for a in protocol['arms']}
    summary=dict(status='verified_complete',test_scored=False,groups=grouped,method_clean=method_clean,
                 training_seconds=result['training_seconds'],stress_seconds=result['stress_seconds'],
                 all_20_feature_predictions_unchanged=True)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# 첫 30패킷 통계 20/37개 비교와 시간간격 민감도','',
        '기존 랜덤 분할·시드 701/702를 그대로 사용했다. 서비스당 학습 2,000개(총 40,000개), 검증 200개(총 4,000개)다. '
        '동일한 원본 ID·라벨·입력 파일 해시를 확인했다. 최종 시험 데이터는 읽거나 채점하지 않았다.','',
        '분류기는 LightGBM 4.6.0이다. 기본 10/16 통계 실험과 같은 학습률 0.05, 31 leaves, 최소 leaf 표본 20, L2=1, '
        '최대 500 rounds, early stopping 30, CPU 1스레드다. 깨끗한 검증 Macro-F1 최대→CE 최소→이른 반복으로 선택했다. '
        '두 군에 같은 학습·선택 기회를 주었으며 선택된 트리 수까지 같지는 않다.','',
        '20개는 로그 패킷 수·로그 총 바이트·역방향 패킷/바이트 비율 4개와 방향별 크기 히스토그램 16개다. '
        '37개는 여기에 로그 지속시간 1개와 방향별 시간 히스토그램 16개를 추가한다. 모두 저장된 첫 30패킷에서 재계산하며 전체 흐름 통계는 쓰지 않았다.','',
        '| 조건 | 정확도 | Macro-Precision | Macro-Recall | Macro-F1 |','|---|---:|---:|---:|---:|']
    for arm,label in [('no_ipt','시간 제외 20개'),('with_ipt','시간 포함 37개')]:
        m=grouped['clean'][arm];lines.append('| '+label+' | '+' | '.join(f'{100*m[k]:.3f}%' for k in ['accuracy','macro_precision','macro_recall','macro_f1'])+' |')
    lines+=['','| 학습 시드 | 20개 F1 | 37개 F1 | 포함−제외 | 선택 rounds(20/37) |','|---|---:|---:|---:|---:|']
    for seed in protocol['seeds']:
        fits={r['arm']:r for r in result['fits'] if r['seed']==seed}
        a,b=[fits[k]['validation']['macro_f1']*100 for k in ['no_ipt','with_ipt']]
        lines.append(f"| {seed} | {a:.3f}% | {b:.3f}% | {b-a:+.3f}%p | {fits['no_ipt']['selected_iteration']}/{fits['with_ipt']['selected_iteration']} |")
    lines+=['','## 서비스별 원본 검증 결과','',
            '| 서비스 | 20개 Precision | 37개 Precision | 20개 Recall | 37개 Recall | 20개 F1 | 37개 F1 | 변화 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,name in enumerate(protocol['classes']):
        a,b=grouped['clean']['no_ipt'],grouped['clean']['with_ipt']
        v=[100*grouped['clean'][arm][k][i] for k in ['precision','recall','f1'] for arm in protocol['arms']]
        lines.append('| '+name+' | '+' | '.join(f'{x:.2f}%' for x in v)+f" | {100*(b['f1'][i]-a['f1'][i]):+.2f}%p |")
    lines+=['','## 학습 후 모델을 고정한 시간 변형 평가','',
        'CNN과 동일한 원시 PPI 변형을 사용했으며, 모든 변형 입력의 SHA256이 CNN 실험과 일치함을 확인했다. '
        '배율 0.25/0.5/2/4, 패킷 간격에 더하는 정규분포 노이즈 σ=1/5/10ms(각 3회)다. '
        '첫 패킷·패딩은 0을 유지하고, 다른 간격은 정수 ms 반올림 후 0~65,000으로 제한한다. '
        '원시 간격을 바꾼 다음 지속시간과 방향별 시간 히스토그램을 포함한 37개 통계를 다시 계산했다. '
        '크기·방향은 바꾸지 않았고 모델을 재학습·재선택하지 않았다.','',
        '| 조건 | 20개 정확도 | 20개 F1 | 37개 정확도 | 37개 F1 | 37개 원본 대비 변화 | CNN 시간 포함 F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group in groups:
        a,b=grouped[group]['no_ipt'],grouped[group]['with_ipt']
        delta=100*(b['macro_f1']-grouped['clean']['with_ipt']['macro_f1'])
        lines.append(f"| {LABELS[group]} | {100*a['accuracy']:.2f}% | {100*a['macro_f1']:.2f}% | {100*b['accuracy']:.2f}% | {100*b['macro_f1']:.2f}% | {delta:+.2f}%p | {100*cnn[group]['with_ipt']['macro_f1']:.2f}% |")
    lines+=['','![시간 변형 비교](comparison.png)','',
        '20개 모델은 모든 조건에서 특징값과 예측 확률까지 정확히 같았다. 노이즈 행은 모델 2시드×노이즈 3회 평균이고, '
        '원본·배율 행은 모델 2시드 평균이다. 반복 변형을 독립된 새 데이터셋으로 세지 않는다.','']
    for title,selected in [('배율',['clean','scale_0.25','scale_0.5','scale_2','scale_4']),
                           ('노이즈',['clean','jitter_1ms','jitter_5ms','jitter_10ms'])]:
        lines += [f'## 서비스별 {title} 민감도: 37개 모델 F1(%)','',
                  '| 서비스 | 20개 고정 | '+' | '.join(LABELS[g] for g in selected)+' |',
                  '|---|---:|'+'---:|'*len(selected)]
        for i,name in enumerate(protocol['classes']):
            values=[grouped['clean']['no_ipt']['f1'][i]]+[grouped[g]['with_ipt']['f1'][i] for g in selected]
            lines.append('| '+name+' | '+' | '.join(f'{100*v:.2f}' for v in values)+' |')
        lines.append('')
    lines += ['## 기존 분류기와 함께 보기','',
              '| 방법 | 시간 제외 F1 | 시간 포함 F1 | 포함−제외 |','|---|---:|---:|---:|']
    for method,m in method_clean.items():
        lines.append(f"| {method} | {100*m['no_ipt']:.2f}% | {100*m['with_ipt']:.2f}% | {100*(m['with_ipt']-m['no_ipt']):+.2f}%p |")
    lines+=['','## 이번 결과에 따른 입력 선택','',
        '**시간 제외를 주력 개발 경로로 하고, 시간 포함은 고정 비교군으로 남기는 제한된 투트랙으로 정한다.** '
        '현재 기본 후보는 SIZE·DIR CNN이다. 통계 단독 20/37개는 CNN보다 낮아 대체 모델로 채택하지 않고, '
        '다음 결합 후보를 검토할 때는 비시간 20개부터 사용한다. 결합 모델은 아직 학습하지 않았다.','',
        '시간 포함의 원본 이득은 CNN +0.83%p, 통계 +1.10%p였다. 하지만 통계 37개는 간격 0.5배에서 9.42%p, '
        '10ms 노이즈에서 6.64%p 하락했다. 원본의 이득을 이유로 IPT를 필수 입력으로 고정하기에는 시간 변형 의존성이 컸다. '
        '반대로 원본·1ms 노이즈에서는 평균 이득이 남았고 일부 서비스에 유익했으므로 완전히 폐기하지 않는다.','',
        '두 경로를 모두 계속 튜닝하거나 자동 전환·앙상블을 도입한다는 뜻은 아니다. 기존 시간 포함 모델을 대조군으로 유지하고 '
        '주력 개선은 시간 제외에 집중한다. 실제 외부 환경에서의 최종 우위는 아직 미확정이다.']
    lines+=['','모두 같은 균등 검증 자료다. CNN에는 공개 사전학습과 다른 모델 구조가 있으므로 통계/시퀀스 입력만의 효과로 해석하지 않는다. '
        '시간 변형 결과 역시 실제 다른 네트워크의 성능이 아니다. 원본 시간의 약 절반이 0ms여서 음수 노이즈를 0으로 제한하는 양의 편향이 있고, '
        '크기·방향·손실 복구·패킷 순서 변화는 재현하지 않았다. 반복해 본 검증 자료에서의 개발 결과다.','',
        '네 개 모델의 저장/복원 예측이 같고, 민감도 평가 전후 모델 상태가 같았다. 56개 예측의 정확도·서비스별 P/R/F1·혼동행렬을 '
        'scikit-learn으로 재계산하고 저장한 정답 로그확률로 CE를 확인했다.','',
        '[전체 지표 CSV](results/overall.csv) · [모든 서비스·조건 P/R/F1 CSV](results/services.csv) · '
        '[원점수](results/results.json) · [조건·특징 정의](protocol.json) · [실행 환경](results/environment.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    plot(grouped,cnn)
    print(json.dumps(dict(clean=method_clean,stress={g:{a:100*m['macro_f1'] for a,m in arms.items()} for g,arms in grouped.items()},
                         training_seconds=result['training_seconds'],stress_seconds=result['stress_seconds']),ensure_ascii=False))


def plot(stats,cnn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True,sharey=True)
    specs=[([.25,.5,1,2,4],['scale_0.25','scale_0.5','clean','scale_2','scale_4'],'IPT multiplier'),
           ([0,1,5,10],['clean','jitter_1ms','jitter_5ms','jitter_10ms'],'Gaussian gap noise: sigma (ms)')]
    for ax,(xs,groups,label) in zip(axes,specs):
        for data,arm,title,color,style in [(stats,'no_ipt','Stats20 (no time)','#d97706','--'),
            (stats,'with_ipt','Stats37 (with time)','#2563eb','-'),
            (cnn,'no_ipt','CNN (no time)','#047857','--'),(cnn,'with_ipt','CNN (with time)','#9333ea','-')]:
            ax.plot(xs,[100*data[g][arm]['macro_f1'] for g in groups],marker='o',label=title,color=color,ls=style,lw=1.8)
        ax.set_xlabel(label);ax.set_xticks(xs);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_xscale('log',base=2);axes[0].set_xticks(specs[0][0],['0.25','0.5','1','2','4'])
    axes[0].set_ylabel('Validation Macro-F1 (%)');axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Timing sensitivity: statistics and CNN\nSame 4,000 flows and identical perturbed inputs',fontsize=12)
    fig.savefig(HERE/'comparison.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
