"""Verify M2 pilot artifacts and compare with the already completed matched student seed."""
import sys
sys.dont_write_bytecode = True
import csv
import json
import numpy as np
import torch
from run_m2 import HERE, ROOT, SOURCE, STUDENT, SEEDS, VARIANTS, MONTHS, digest, dump, array_digest, metrics, Guard

LABELS={'full':'전체 입력','no_ipt':'IPT 제외','no_dir':'DIR 제외','no_size':'SIZE 제외'}


def write_csv(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    guard=Guard(); guard.check(force=True)
    status=json.loads((HERE/'status.json').read_text())
    assert status['state']=='completed' and status['completed_fits']==4 and status['evaluations']==12
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert protocol['seeds']==[201]
    for name,expected in protocol['source_hashes'].items():
        assert digest(SOURCE/name)==expected
    for name,expected in protocol['code_hashes'].items():
        assert digest(ROOT/name)==expected
    assert digest(ROOT/protocol['pretrained_path'])==protocol['pretrained_sha256']
    assert digest(STUDENT/'protocol.json')==protocol['student_protocol_sha256']
    artifacts=json.loads((HERE/'artifacts.json').read_text())
    for name,expected in artifacts.items():
        assert digest(HERE/name)==expected,name
    student_artifacts=json.loads((STUDENT/'artifacts.json').read_text())
    records={}; fit_rows=[]; initial=set()
    for variant in VARIANTS:
        guard.check(force=True)
        folder=HERE/'fits'/f'{variant}_s201'
        record=json.loads((folder/'metrics.json').read_text())
        payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        assert record['completed'] and record['completed_updates']==1600 and record['examples_seen']==200000
        assert record['bn_statistics_unchanged'] and record['parameters']==695593
        assert record['best_sha256']==digest(folder/'best.pt')
        assert record['protocol_sha256']==digest(HERE/'protocol.json')
        assert payload['meta']['seed']==201 and payload['meta']['variant']==variant
        assert payload['epoch']==record['selected_epoch']
        assert all(torch.isfinite(v).all() for v in payload['model'].values())
        initial.add(record['initial_state_sha256'])
        fit_rows.append(dict(variant=variant,seed=201,selected_epoch=record['selected_epoch'],
                             train_uniform_f1=record['training']['uniform_macro_f1'],
                             validation_natural_f1=record['validation']['macro_f1'],
                             elapsed_seconds=record['elapsed_seconds'],paused_seconds=record['paused_seconds']))
        for month in MONTHS:
            path=HERE/'evaluation'/month/f'{variant}_s201'
            result=json.loads((path/'metrics.json').read_text())
            assert result['checkpoint_sha256']==record['best_sha256']
            with np.load(path/'predictions.npz',allow_pickle=False) as prediction:
                assert array_digest(prediction['id'])==result['source_id_sha256']
                assert array_digest(prediction['y'])==result['source_y_sha256']
                assert metrics(prediction['y'],prediction['pred'],20)==result['metrics']
                if month=='202501':
                    with np.load(SOURCE/'inputs/google_only20_s201.npz') as training:
                        assert not len(np.intersect1d(training['id'],prediction['id']))
            records['M2',month,variant]=result
            student_path=STUDENT/'evaluation'/month/f'{variant}_s201'/'metrics.json'
            assert digest(student_path)==student_artifacts[str(student_path.relative_to(STUDENT))]
            student=json.loads(student_path.read_text())
            assert student['source_id_sha256']==result['source_id_sha256']
            assert student['source_y_sha256']==result['source_y_sha256']
            records['student',month,variant]=student
    assert len(initial)==1
    rows=[]
    for month in MONTHS:
        m2_base=records['M2',month,'full']['metrics']['uniform_macro_f1']
        student_base=records['student',month,'full']['metrics']['uniform_macro_f1']
        for variant in VARIANTS:
            teacher=records['M2',month,variant]['metrics']
            student=records['student',month,variant]['metrics']
            rows.append(dict(month=month,variant=variant,seed=201,n=teacher['n'],
                             m2_uniform_macro_f1=teacher['uniform_macro_f1'],student_uniform_macro_f1=student['uniform_macro_f1'],
                             m2_delta_pp=100*(teacher['uniform_macro_f1']-m2_base),
                             student_delta_pp=100*(student['uniform_macro_f1']-student_base),
                             teacher_student_gap_pp=100*(teacher['uniform_macro_f1']-student['uniform_macro_f1']),
                             gap_change_pp=100*((teacher['uniform_macro_f1']-student['uniform_macro_f1'])-(m2_base-student_base)),
                             m2_natural_macro_f1=teacher['macro_f1'],student_natural_macro_f1=student['macro_f1'],
                             m2_accuracy=teacher['accuracy'],student_accuracy=student['accuracy']))
    write_csv('comparison.csv',rows); write_csv('fit_summary.csv',fit_rows)
    bykey={(r['month'],r['variant']):r for r in rows}
    ranking=sorted(list(VARIANTS)[1:],key=lambda v:np.mean([bykey[m,v]['m2_delta_pp'] for m in MONTHS[1:]]))
    lines=['# M2 채널 제거 로컬 파일럿', '',
           '**사용자가 선택한 빠른 확인 범위: seed 201, 전체 입력/IPT 제외/DIR 제외/SIZE 제외 4회 미세조정과 12건 월별 평가 완료.**', '',
           f'실행 {status["elapsed_seconds"]/60:.2f}분, 자원 양보 대기 {status["paused_seconds"]:.1f}초, 클라우드 비용 0 CU. 사전 점검의 32updates는 본학습에 포함하지 않았다.', '',
           '## 조건과 비교 범위', '',
           '- M2: 공개 CESNET 사전학습 backbone + pooled448 분류기, 695,593파라미터. 기존 M2 학습률 0.0001, AdamW/weight_decay0.0001, 50epoch, batch128, 1,600updates, 5epoch warmup+cosine.',
           '- Google 내부 20서비스, 1월 서비스당 200개(4,000개), 2월 검증 3,933개. 방금 학생 실험과 동일한 원본 파일·seed201·배치 순서·1/4/5월 평가 행.',
           '- M2 각 조건은 같은 공개 가중치와 같은 초기 head에서 시작했다. BatchNorm 사전학습 running statistics는 고정, affine와 GeM p를 포함한 가중치는 학습.',
           '- 정답 CE로 미세조정하며, 2월 자연분포 Macro-F1 → 낮은 CE → 빠른 epoch 순으로 체크포인트 선택. 평가 월로 선택하거나 추가 학습하지 않음.',
           '- 각 채널은 타깃 미세조정과 평가에서 모두 0으로 제거한다. IPT/SIZE는 독립 임베딩의 padding 0, DIR은 두 one-hot 성분 모두 0이다. 원래 M2처럼 별도 유효길이 마스크를 추가하지 않았다.',
           '- GeM은 기존과 동일한 수식·학습 파라미터를 로그 공간에서 계산했다. 모든 조건에 같은 안정화 계산을 적용했다. 초기 CPU 출력의 원래 GeM 대비 최대 차이는 사전 점검 기록에 있다.',
           '- 이번 M2 네 조건 모두 MPS FP32. 학생은 이미 완료된 로컬 MPS seed201의 해당 네 조건을 재사용했다. 학생 5seed 평균을 M2 단일 seed와 섞어 비교하지 않았다.', '',
           '## M2 결과', '',
           '서비스균등가중 Macro-F1(%). 단일 seed 수치이며 평균±표준편차가 아니다.', '',
           '| 조건 | 1월 | 4월 | 5월 |', '|---|---:|---:|---:|']
    for variant in VARIANTS:
        values=[f'{100*bykey[m,variant]["m2_uniform_macro_f1"]:.2f}' for m in MONTHS]
        lines.append('| '+' | '.join([LABELS[variant]]+values)+' |')
    lines+=['', '## 같은 seed의 교사·학생 비교', '',
            '각 모델 자신의 전체 입력 대비 변화(pp). 음수는 채널 제거 후 하락. gap 변화가 음수면 교사−학생 격차가 줄었다는 뜻이다.', '',
            '| 월 | 조건 | M2 F1(%) | 학생 F1(%) | M2 변화(pp) | 학생 변화(pp) | 격차 변화(pp) |',
            '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["month"]} | {LABELS[row["variant"]]} | {100*row["m2_uniform_macro_f1"]:.2f} | {100*row["student_uniform_macro_f1"]:.2f} | {row["m2_delta_pp"]:+.2f} | {row["student_delta_pp"]:+.2f} | {row["gap_change_pp"]:+.2f} |')
    lines+=['', '## 관측과 한계', '',
            '이 seed의 4·5월 평균에서 M2의 제거 손실이 큰 순서는 **'+' → '.join(LABELS[v].replace(' 제외','') for v in ranking)+'**이다. 다만 IPT와 DIR의 순서는 월에 따라 바뀌므로 두 채널의 우열은 확정하지 않는다.', '',
            f'SIZE 제거 시 4월/5월 M2는 {-bykey["202504","no_size"]["m2_delta_pp"]:.2f}/{-bykey["202505","no_size"]["m2_delta_pp"]:.2f}pp, 같은 seed 학생은 {-bykey["202504","no_size"]["student_delta_pp"]:.2f}/{-bykey["202505","no_size"]["student_delta_pp"]:.2f}pp 하락했다. 교사–학생 격차는 각각 {-bykey["202504","no_size"]["gap_change_pp"]:.2f}/{-bykey["202505","no_size"]["gap_change_pp"]:.2f}pp 줄었다.', '',
            f'IPT 제거도 M2는 {-bykey["202504","no_ipt"]["m2_delta_pp"]:.2f}/{-bykey["202505","no_ipt"]["m2_delta_pp"]:.2f}pp 하락했지만 학생은 {-bykey["202504","no_ipt"]["student_delta_pp"]:.2f}/{-bykey["202505","no_ipt"]["student_delta_pp"]:.2f}pp 하락에 그쳤다. 학생에서 IPT의 제거 효과가 작다고 해서 입력 자체에 유용한 정보가 적다고 단정할 수 없다.', '',
            '교사와 학생에서 채널 제거에 따른 변화가 다르면 입력 단서 활용 방식이 다를 가능성을 보여준다. 단순히 격차가 줄었다는 사실만으로 그 채널이 격차의 유일한 원인이라고 확정할 수는 없다.',
            '**M2의 공개 사전학습 단계는 원래 모든 채널을 사용했다.** 이번 실험은 사전학습 자체를 채널 없이 다시 한 것이 아니라, 고정된 공개 사전학습에서 시작해 타깃 미세조정·평가 입력을 제거한 실험이다.', '',
            '- M2와 학생은 각자의 기존 학습률·표현·사전학습·BN 정책을 사용한다. 순수한 구조 크기 하나의 인과효과가 아니라 두 학습 방식의 채널 민감도 비교다.',
            '- 1seed 파일럿이므로 seed 간 안정성·유의성은 미확인이다. 5seed 확장이나 추가 조합은 실행하지 않았다.',
            '- 이미 분석한 4·5월의 탐색적 평가다. Q1 전체 데이터·KD 학생에 대한 채널 중요도로 일반화하지 않는다.',
            '- 모델별 채널 손실은 상호작용·중복 정보 때문에 더해서 전체 성능을 분해할 수 없다.', '',
            '## 검증과 원본', '',
            '입력·사전학습·실행 코드 해시, 조건별 동일 초기 가중치, 4×1,600updates, BN 통계 고정, 체크포인트와 12개 예측의 행·정답·혼동행렬을 확인했다. 1월 학습/평가 ID는 겹치지 않는다.', '']
    for name,label in [('protocol.json','고정 설정'),('preflight.json','수치·채널 제거 사전 점검'),('status.json','완료 원장'),
                       ('comparison.csv','교사·학생 원본 비교 수치'),('fit_summary.csv','학습·검증·선택 epoch'),('artifacts.json','결과 SHA256'),('verification.json','최종 검증')]:
        lines.append(f'- [{label}]({HERE/name})')
    lines.append(f'- [기존 학생 5seed 보고서]({STUDENT/"report.md"})')
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(passed=True,completed_fits=4,evaluations=12,artifacts_checked=len(artifacts),
                                      initial_weights_matched=True,student_seed=201,identical_evaluation_rows=True,
                                      prediction_metrics_recomputed=True,january_train_eval_disjoint=True,
                                      report_sha256=digest(HERE/'report.md')))
    print(json.dumps(dict(status=status,comparison=rows),indent=2))


if __name__=='__main__':
    main()
