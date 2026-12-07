"""Verify downloaded predictions, then write the user-facing comparison."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent


def main():
    out = HERE/'cnn_development'
    summary = json.loads((out/'results.json').read_text())
    protocol = json.loads((HERE/'cnn_bundle/protocol.json').read_text())
    assert summary['status']=='complete' and not summary['test_scored']
    results = summary['results']
    with np.load(HERE/'cnn_bundle/validation.npz') as z: val = dict(z)
    for r in results:
        path = out/f"{r['arm']}_s{r['seed']}"/'validation_predictions.npz'
        with np.load(path) as z: predictions = dict(z)
        assert np.array_equal(predictions['id'],val['id'])
        assert np.array_equal(predictions['y'],val['y'])
        pred = predictions['logits'].argmax(1)
        p,recall,f1,support = precision_recall_fscore_support(val['y'],pred,labels=np.arange(20),zero_division=0)
        for key,value in [('precision',p),('recall',recall),('f1',f1),('support',support),
                          ('confusion',confusion_matrix(val['y'],pred,labels=np.arange(20)))]:
            assert np.allclose(value,r['validation'][key],rtol=0,atol=1e-12), key
    for seed in protocol['seeds']:
        pair = [r for r in results if r['seed']==seed]
        for key in ['initial_state_sha256','batch_order_sha256','train_artifact_sha256',
                    'validation_artifact_sha256','completed_updates']:
            assert pair[0][key]==pair[1][key], key
    names = {'no_ipt':'시간 제외','with_ipt':'시간 포함'}
    lines = ['# CNN 시간간격 포함·제외 대응 비교','',
        '서비스당 학습 2,000개(총 40,000개), 서비스당 검증 200개(총 4,000개). '
        '2025년 1~5월을 섞은 고정 랜덤 분할의 검증 결과다. 최종 시험 결과는 아니다.', '',
        '공개 QUIC22 사전학습 CNN에서 새 분류 헤드를 붙여 각 50 epoch 학습했다. '
        'IPT를 처음부터 0으로 만드는 것 외에는 시작 가중치·표본·배치 순서·학습 일정·모델 선택 규칙을 맞췄다. '
        '각 695,593 파라미터, 15,650 업데이트다.', '',
        '| 조건 | 정확도 | Macro-Precision | Macro-Recall | Macro-F1 |',
        '|---|---:|---:|---:|---:|']
    for arm in protocol['arms']:
        m=summary['means'][arm]
        lines.append('| '+names[arm]+' | '+' | '.join(f'{100*m[k]:.3f}%' for k in ['accuracy','macro_precision','macro_recall','macro_f1'])+' |')
    delta=100*(summary['means']['with_ipt']['macro_f1']-summary['means']['no_ipt']['macro_f1'])
    lines += ['',f'두 학습 시드 평균 Macro-F1 변화(포함−제외)는 **{delta:+.3f}%p**다. 두 시드는 같은 검증 분할에서 학습 표본과 초기화가 달라진 반복이며, 독립적인 두 데이터 분할이나 통계적 유의성 검정이 아니다.','',
              '| 시드 | 시간 제외 F1 | 시간 포함 F1 | 변화 | 선택 epoch(제외/포함) |',
              '|---|---:|---:|---:|---:|']
    for seed in protocol['seeds']:
        pair={r['arm']:r for r in results if r['seed']==seed}
        a,b=[pair[k]['validation']['macro_f1']*100 for k in ['no_ipt','with_ipt']]
        lines.append(f"| {seed} | {a:.3f}% | {b:.3f}% | {b-a:+.3f}%p | {pair['no_ipt']['selected_epoch']}/{pair['with_ipt']['selected_epoch']} |")
    lines += ['', '서비스별 값은 두 시드 평균이다. 각 서비스의 검증 표본은 200개다.','',
              '| 서비스 | 제외 Precision | 포함 Precision | 제외 Recall | 포함 Recall | 제외 F1 | 포함 F1 | F1 변화 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,name in enumerate(protocol['classes']):
        values=[100*float(np.mean([r['validation'][k][i] for r in results if r['arm']==arm]))
                for k in ['precision','recall','f1'] for arm in ['no_ipt','with_ipt']]
        lines.append('| '+name+' | '+' | '.join(f'{v:.2f}%' for v in values)+f' | {values[-1]-values[-2]:+.2f}%p |')
    lines += ['', '저장된 네 예측의 서비스별 지표·혼동행렬을 scikit-learn으로 재계산해 일치를 확인했다. '
              '시드별 대응 가중치·표본·배치 해시 및 총 업데이트 수도 확인했다.', '',
              '공개 출발 모델은 원래 시간 채널을 포함해 사전학습됐다. 이번 결과는 그 출발점에서 미세조정·추론 시 IPT 관측을 제거한 효과다. '
              '세 채널 전체 입력 그룹으로 분리한 자료에서 시간 채널을 없애면 SIZE·DIR 표현이 학습과 같아지는 검증 표본이 각각 73/75개 있다. '
              '같은 표본 조건을 유지하고 이 한계를 공개한다.', '',
              '[시드별 원점수](cnn_development/results.json) · [서비스별 CSV](cnn_development/service_comparison.csv) · '
              '[시드별 서비스 CSV](cnn_development/service_results.csv) · [조건](cnn_bundle/protocol.json) · '
              '[실행 환경](cnn_development/environment.json)', '']
    (HERE/'CNN_RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='verified',means=summary['means'],macro_f1_delta_pp=delta),ensure_ascii=False))


if __name__=='__main__': main()
