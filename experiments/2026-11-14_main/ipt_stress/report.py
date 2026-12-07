"""Independently check stored labels/predictions and summarize all fixed conditions."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

HERE=Path(__file__).resolve().parent
LABELS={'clean':'원본','scale_0.25':'0.25배','scale_0.5':'0.5배','scale_2':'2배','scale_4':'4배',
        'jitter_1ms':'노이즈 σ=1ms','jitter_5ms':'노이즈 σ=5ms','jitter_10ms':'노이즈 σ=10ms'}


def main():
    out=HERE/'results'
    result=json.loads((out/'results.json').read_text())
    protocol=json.loads((HERE/'bundle/protocol.json').read_text())
    env=json.loads((out/'environment.json').read_text())
    assert result['status']=='complete' and not result['test_scored'] and result['model_state_unchanged']
    digest=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    assert env['protocol_sha256']==digest(HERE/'bundle/protocol.json')
    assert env['runner_sha256']==digest(HERE/'run.py')==protocol['runner_sha256']
    for name,sha in protocol['artifacts'].items():assert digest(HERE/'bundle'/name)==sha,name
    with np.load(out/'predictions.npz') as z:predictions=dict(z)
    with np.load(HERE/'bundle/validation.npz') as z:val=dict(z)
    assert np.array_equal(predictions['id'],val['id']) and np.array_equal(predictions['y'],val['y'])
    expected={c['name']+f'__{a}_s{s}' for c in protocol['conditions'] for a in protocol['arms'] for s in protocol['model_seeds']}
    assert set(predictions['run_names'])==expected and len(result['records'])==len(expected)==56
    lookup=dict(zip(predictions['run_names'],predictions['pred']))
    seen=set()
    for r in result['records']:
        key=r['condition']+f"__{r['arm']}_s{r['model_seed']}";assert key not in seen;seen.add(key)
        pred=lookup[key]
        p,recall,f1,support=precision_recall_fscore_support(val['y'],pred,labels=np.arange(20),zero_division=0)
        for key2,value in [('precision',p),('recall',recall),('f1',f1),('support',support),
                          ('confusion',confusion_matrix(val['y'],pred,labels=np.arange(20))),
                          ('accuracy',np.mean(pred==val['y'])),('macro_f1',f1.mean()),
                          ('macro_precision',p.mean()),('macro_recall',recall.mean())]:
            assert np.allclose(value,r['metrics'][key2],rtol=0,atol=1e-12),key2
        baseline=lookup[f"clean__{r['arm']}_s{r['model_seed']}"]
        assert np.isclose(np.mean(pred!=baseline),r['changed_prediction_fraction'],atol=5e-8,rtol=0)
        if r['arm']=='no_ipt':assert np.array_equal(pred,baseline) and r['max_logit_change']==0
    groups=list(LABELS)
    grouped={}
    for group in groups:
        grouped[group]={}
        for arm in protocol['arms']:
            records=[r for r in result['records'] if r['group']==group and r['arm']==arm]
            assert len(records)==(6 if group.startswith('jitter') else 2)
            grouped[group][arm]={k:np.mean([r['metrics'][k] for r in records],axis=0).tolist()
                                 for k in ['accuracy','macro_precision','macro_recall','macro_f1','precision','recall','f1']}
            grouped[group][arm]['changed_prediction_fraction']=float(np.mean([r['changed_prediction_fraction'] for r in records]))
            grouped[group][arm]['model_seed_f1']={str(s):float(np.mean([r['metrics']['macro_f1'] for r in records if r['model_seed']==s])) for s in protocol['model_seeds']}
    with (out/'overall.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['condition','arm','accuracy','macro_precision','macro_recall','macro_f1',
                                             'f1_change_pp','changed_prediction_fraction','seed701_f1','seed702_f1'])
        for group in groups:
            for arm in protocol['arms']:
                m=grouped[group][arm];delta=100*(m['macro_f1']-grouped['clean'][arm]['macro_f1'])
                writer.writerow([group,arm]+[m[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']]+[delta,
                    m['changed_prediction_fraction'],m['model_seed_f1']['701'],m['model_seed_f1']['702']])
    with (out/'services.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['condition','arm','service','support','precision','recall','f1','f1_change_pp'])
        for group in groups:
            for arm in protocol['arms']:
                m=grouped[group][arm]
                for i,name in enumerate(protocol['classes']):
                    writer.writerow([group,arm,name,200,m['precision'][i],m['recall'][i],m['f1'][i],
                                     100*(m['f1'][i]-grouped['clean'][arm]['f1'][i])])
    summary=dict(status='verified_complete',test_scored=False,device=env['device'],elapsed_seconds=result['elapsed_seconds'],
                 frozen_models=True,baseline_checks=result['baseline_checks'],
                 no_ipt_all_logits_exactly_unchanged=True,groups=grouped)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# 고정 CNN의 시간간격 배율·노이즈 민감도','',
        '기존 시간 포함/제외 CNN의 시드 701·702 체크포인트 네 개를 고정했다. 재학습, 추가 모델 선택, 보정은 하지 않았다. '
        '서비스당 200개씩 총 4,000개의 기존 검증 자료를 사용했고, 최종 시험 자료는 사용하지 않았다.','',
        '배율은 0.25·0.5·2·4배다. 노이즈는 저장된 각 IPT에 독립적인 정규분포 N(0, σ²)를 더하며 σ는 1·5·10ms다. '
        '노이즈 시드 801·802·803을 사용하고 같은 난수값을 네 모델 및 세 강도에서 공유했다. '
        '원본과 배율은 모델 2시드 평균, 노이즈는 모델 2시드×노이즈 3회 평균이다. 같은 검증 표본의 반복 변형이며 6개의 독립 데이터셋이 아니다.','',
        '첫 패킷과 패딩 시간은 0으로 유지했다. 유효한 나머지 시간만 변형하고 정수 ms로 반올림한 뒤 0~65,000ms로 제한했다. '
        '패킷 크기·방향·순서·라벨은 그대로다. 원본 유효 간격(첫 패킷 제외)의 중앙값은 1ms, 0ms 비율은 약 49.47%다. '
        '음수 노이즈를 0으로 제한하므로 0 근처에서는 실제 평균 변화가 양수가 된다. 배율 역시 ms 반올림과 상한 제한의 영향을 포함한다.','',
        '| 조건 | 시간 제외 정확도 | 시간 제외 F1 | 시간 포함 정확도 | 시간 포함 F1 | 포함군 F1 변화 |',
        '|---|---:|---:|---:|---:|---:|']
    for group in groups:
        a,b=grouped[group]['no_ipt'],grouped[group]['with_ipt']
        delta=100*(b['macro_f1']-grouped['clean']['with_ipt']['macro_f1'])
        lines.append(f"| {LABELS[group]} | {100*a['accuracy']:.2f}% | {100*a['macro_f1']:.2f}% | {100*b['accuracy']:.2f}% | {100*b['macro_f1']:.2f}% | {delta:+.2f}%p |")
    lines+=['','![전체 민감도 곡선](sensitivity.png)','',
        '시간 제외군은 모든 조건에서 분류 결과뿐 아니라 출력 logit까지 원본과 정확히 같았다. '
        '이는 해당 모델이 IPT를 사용하지 않는다는 확인이며 다른 네트워크에서도 강건하다는 증거가 아니다.','',
        '아래 서비스별 표는 **시간 포함 모델**의 F1(%)이다. 시간 제외 기준값은 모든 조건에서 동일하다. '
        '각 조건·모델의 전체 및 서비스별 Precision/Recall/F1은 CSV에도 저장했다.','']
    for title,selected in [('배율 변화',['clean','scale_0.25','scale_0.5','scale_2','scale_4']),
                           ('노이즈 변화',['clean','jitter_1ms','jitter_5ms','jitter_10ms'])]:
        lines += [f'## 서비스별 {title}','',
                  '| 서비스 | 시간 제외 고정 | '+' | '.join(LABELS[g] for g in selected)+' |',
                  '|---|---:|'+'---:|'*len(selected)]
        for i,name in enumerate(protocol['classes']):
            values=[grouped['clean']['no_ipt']['f1'][i]]+[grouped[g]['with_ipt']['f1'][i] for g in selected]
            lines.append('| '+name+' | '+' | '.join(f'{100*v:.2f}' for v in values)+' |')
        lines.append('')
    lines += ['## 해석과 실행 기록','',
        '이 실험은 입력에 저장된 시간간격 값의 변화에 대한 민감도 검사다. 동일한 지연을 모든 패킷 시각에 더하는 실험이나 '
        '실제 네트워크의 RTT·혼잡·손실 복구를 재현한 실험이 아니다. 크기·방향이 변하는 상황은 평가하지 않았다. '
        '따라서 시간 제외 모델의 불변성을 외부 환경 성능으로 해석하지 않는다.','',
        '자동 승인 검토가 새 코랩 세션으로의 자료·학습 모델 전송을 거부해 추가 업로드를 하지 않았다. '
        '빈 코랩 세션을 종료하고 로컬 MPS GPU로 평가했다. 변형 전 네 모델 모두 기존 Colab 예측 라벨과 일치했고, '
        '미세한 부동소수점 출력 차이는 기록했다. 모델 전체 상태의 전후 해시가 같고 모든 변형에서 eval 모드를 유지했다. '
        '저장된 56개 예측의 정확도·서비스별 P/R/F1·혼동행렬을 scikit-learn으로 다시 계산해 일치를 확인했다.','',
        '[전체 지표 CSV](results/overall.csv) · [모든 서비스·조건 P/R/F1 CSV](results/services.csv) · '
        '[원점수](results/results.json) · [조건과 모델 해시](bundle/protocol.json) · [실행 환경](results/environment.json)','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    plot(grouped)
    print(json.dumps({g:{a:{k:v for k,v in m.items() if k in ['accuracy','macro_f1','model_seed_f1']} for a,m in arms.items()} for g,arms in grouped.items()}))


def plot(grouped):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True,sharey=True)
    specs=[([.25,.5,1,2,4],['scale_0.25','scale_0.5','clean','scale_2','scale_4'],'IPT multiplier'),
           ([0,1,5,10],['clean','jitter_1ms','jitter_5ms','jitter_10ms'],'Gaussian gap noise: sigma (ms)')]
    for ax,(xs,groups,label) in zip(axes,specs):
        for arm,title,color in [('with_ipt','With IPT','#2563eb'),('no_ipt','Without IPT','#d97706')]:
            ys=[100*grouped[g][arm]['macro_f1'] for g in groups]
            ax.plot(xs,ys,marker='o',label=title,color=color,lw=2)
        ax.set_xlabel(label);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        ax.set_xticks(xs);ax.legend(frameon=False)
    axes[0].set_xscale('log',base=2);axes[0].set_xticks(specs[0][0],['0.25','0.5','1','2','4'])
    axes[0].set_ylabel('Validation Macro-F1 (%)')
    fig.suptitle('Frozen CNN timing-input sensitivity\nSame 4,000 flows; 2 model seeds; 3 noise repeats',fontsize=12)
    fig.savefig(HERE/'sensitivity.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
