"""Cross-check Colab predictions against the local source and write the result tables."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / '2026-11-15_overnight53_local/data'
P = json.loads((HERE / 'protocol.json').read_text())
NAMES = {'google_included20':'혼합 20종', 'google_only20':'Google 계열 20종',
         'non_google13':'비Google 13종'}


def main():
    y, sp, mo = (np.load(CACHE/f'{field}.npy', mmap_mode='r') for field in ('y','split','month'))
    table, monthly, services = [], [], []
    for name, display in NAMES.items():
        result = json.loads((HERE/'results'/f'{name}.json').read_text())
        codes = P['cohorts'][name]['codes']
        lut = np.full(53, -1)
        lut[codes] = np.arange(len(codes))
        rows = np.flatnonzero((sp == P['test_split']) & np.isin(y, codes))
        gold = lut[y[rows]]
        months = mo[rows]
        pred = np.load(HERE/'results'/f'{name}_prediction.npy')
        assert pred.shape == gold.shape
        for m in ['all', *P['months']]:
            mask = slice(None) if m=='all' else months==m
            a, b = gold[mask], pred[mask]
            metric = result['test'] if m=='all' else result['by_month'][str(m)]
            f1 = f1_score(a,b,average='macro', labels=np.arange(len(codes)), zero_division=0)
            acc = accuracy_score(a,b)
            assert np.array_equal(confusion_matrix(a,b,labels=np.arange(len(codes))), metric['confusion'])
            assert np.allclose([f1,acc],[metric['macro_f1'],metric['accuracy']],rtol=0,atol=1e-14)
            row = [display,m,len(a),float(f1),float(acc)]
            if m=='all':
                table.append([display,result['counts']['train'],result['counts']['selection'],
                              len(a),float(f1),float(acc),result['best_epoch']])
            else:
                monthly.append(row)
        for cls, support, f1 in zip(result['classes'], result['test']['support'], result['test']['f1']):
            services.append([display,cls,support,f1])
    for name, headers, rows in [
        ('scores',['cohort','train','validation','test','macro_f1','accuracy','selected_epoch'],table),
        ('months',['cohort','month','test','macro_f1','accuracy'],monthly),
        ('services',['cohort','service','test','f1'],services)]:
        with (HERE/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            writer=csv.writer(fp)
            writer.writerow(headers)
            writer.writerows(rows)
    for row in table:
        print(row)
    lines = ['# 중간발표 서비스 구성별 12개월 분류 성능', '',
             '2024년 6월부터 2025년 5월까지의 CESNET-QUICEXT-25 XS를 사용했다. '
             '중간발표 서비스 목록을 그대로 두고 M2 교사 CNN을 구성별로 따로 학습했다. '
             'Macro-F1은 실제 시험 빈도에서 서비스별 F1을 계산한 뒤 동일 비중으로 평균한 값이다.', '',
             '| 서비스 구성 | 학습 건수 | 검증 건수 | 시험 건수 | Macro-F1 | 정확도 |',
             '|---|---:|---:|---:|---:|---:|']
    for name, train, val, test, f1, acc, epoch in table:
        lines.append(f'| {name} | {train:,} | {val:,} | {test:,} | {f1:.2%} | {acc:.2%} |')
    lines.extend(['', '## 월별 시험 Macro-F1', '',
                  '| 시험 월 | 혼합 20종 | Google 계열 20종 | 비Google 13종 |',
                  '|---|---:|---:|---:|'])
    for month in P['months']:
        scores = [f'{f1:.2%}' for _, m, _, f1, _ in monthly if m == month]
        lines.append('| ' + ' | '.join([f'{month//100}-{month%100:02d}', *scores]) + ' |')
    lines.extend(['', '## 실험 조건', '',
                  '- 각 흐름의 첫 최대 30패킷에서 크기·방향·패킷 간 시간만 입력했다. '
                  '첫 30패킷 크기와 방향이 완전히 같은 흐름은 같은 분할에 배치했다.',
                  '- 기존 분할의 약 70%를 학습, 10%를 검증, 10%를 시험에 사용했다. '
                  '나머지 10%는 기존 보정용 분할이다. 각 구성에 속한 학습·검증·시험 행을 전부 썼다.',
                  '- 코랩 NVIDIA L4에서 구성별로 공개 QUIC22 가중치부터 새로 미세조정했다. '
                  '시드 201, 배치 512, 최대 학습률 0.0001, AdamW, 2에포크를 공통으로 사용했다. '
                  '검증 Macro-F1이 가장 높은 에포크에서 시험 예측을 확정했다.',
                  '- 12개월이 학습과 시험 양쪽에 들어간다. 점수는 같은 기간에서 분리해 둔 흐름의 분류 성능이다. '
                  '중간발표 당시에는 1월 서비스당 200건으로 학습해 4·5월에 평가했다. 두 실험은 학습량과 평가 방식이 모두 다르다.',
                  '', '[월별 점수와 시험 건수](months.csv) · [서비스별 F1과 시험 건수](services.csv) · '
                  '[서비스 목록과 분할 설정](protocol.json) · [모델·예측·혼동행렬](results.zip)'])
    (HERE/'결과.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
