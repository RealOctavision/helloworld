"""Explain the observed teacher-minus-compact F1 gap without selecting another model."""
import csv
from pathlib import Path
import sys
from statistics import mean

import numpy as np

HERE=Path(__file__).resolve().parent
CAMP=HERE.parent
sys.path.insert(0,str(CAMP/'evaluation'))
from readout import CLASSES, MONTHS, SEEDS, full_meta, get_prediction, file_sha, arr_sha
import json

def metrics(matrix,c):
    tp=int(matrix[c,c]);pred=int(matrix[:,c].sum());support=int(matrix[c].sum())
    return (100*tp/pred if pred else 0,100*tp/support,200*tp/(pred+support),pred,support)

def evaluate():
    rows=[];seed_scores=[]
    for month in MONTHS:
        meta=full_meta(month);y=meta['y']
        for seed in SEEDS:
            t,_=get_prediction('M2',seed,month,meta)
            path=CAMP/'factorized_control/predictions'/f'D_KD_s{seed}_{month}.npy'
            record=json.loads(path.with_suffix('.json').read_text())
            assert file_sha(path) in record.values() and arr_sha(meta['id']) in record.values()
            p=np.load(path)
            cm=[np.bincount(y*20+z,minlength=400).reshape(20,20) for z in (t,p)]
            af=[];bf=[]
            for c,name in enumerate(CLASSES):
                a=metrics(cm[0],c);b=metrics(cm[1],c)
                af.append(a[2]);bf.append(b[2])
                confused=cm[1][c].copy();confused[c]=0
                rows.append(dict(month=month,seed=seed,service=name,true_n=a[-1],
                                 teacher_precision=a[0],student_precision=b[0],teacher_recall=a[1],
                                 student_recall=b[1],teacher_f1=a[2],student_f1=b[2],
                                 teacher_minus_student_pp=a[2]-b[2],
                                 contribution_to_macro_gap_pp=(a[2]-b[2])/20,
                                 teacher_called=a[3],student_called=b[3],
                                 student_most_frequent_wrong_class=CLASSES[int(confused.argmax())],
                                 student_most_frequent_wrong_count=int(confused.max())))
            seed_scores.append((month,seed,mean(af),mean(bf)))
    with (HERE/'failed_seed_services.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows,seed_scores

rows,score=evaluate()
lines=['# 왜 205번은 학교 목표를 놓쳤나','',
       '가중치를 다시 고르지 않고 공식 평가의 정답·예측만으로 손실을 분해했다. 서비스별 F1 차이의 20분의 1이 일반 Macro-F1 격차에 주는 기여다. 이 표는 알려진 실패의 기술 분석으로, 학습자료나 모델 수정을 위한 선정 기준으로 사용하지 않았다.','']
for month in MONTHS:
    group=[t for t in score if t[0]==month]
    _,_,ta,sa=next(t for t in group if t[1]==205)
    others=[t for t in group if t[1]!=205]
    tbase=mean(t[2] for t in others);sbase=mean(t[3] for t in others)
    worst=sorted([r for r in rows if r['month']==month and r['seed']==205],
                 key=lambda r:r['teacher_minus_student_pp'],reverse=True)
    lines+=[f'## {month[-1]}월','',f'205번의 교사 {ta:.2f}%, 학생 {sa:.2f}%, 격차 {ta-sa:.2f}%p였다. 나머지 네 시드 평균 교사 {tbase:.2f}%, 학생 {sbase:.2f}%, 격차 {tbase-sbase:.2f}%p와 비교하면, 205번의 교사는 {ta-tbase:+.2f}%p, 학생은 {sa-sbase:+.2f}%p였다. 그 결과 간격이 {(ta-sa)-(tbase-sbase):+.2f}%p 더 벌어졌다.','',
            '| 205번의 손실 기여 상위 서비스 | 실제 행 수 | 교사 → 학생 F1 | 교사 → 학생 정밀도 | 교사 → 학생 재현율 | 전체 F1 격차 기여 |',
            '|---|---:|---:|---:|---:|---:|']
    for r in worst[:5]:
        lines.append('| {service} | {true_n:,} | {teacher_f1:.2f} → {student_f1:.2f}% | {teacher_precision:.2f} → {student_precision:.2f}% | {teacher_recall:.2f} → {student_recall:.2f}% | {contribution_to_macro_gap_pp:+.3f}%p |'.format(**r))
    lines+=['',f"이 다섯 서비스의 합산 기여는 {sum(r['contribution_to_macro_gap_pp'] for r in worst[:5]):.2f}%p다. 다른 서비스 중 학생이 교사를 앞선 경우는 전체 격차를 반대로 줄인다.",'']
lines+=['203번은 4월 격차 2.43%p로 기준 밖이고 5월 1.78%p로 기준 안이다. 원 교사와 압축 학생은 각 시드 안에서 동일한 자료를 보았지만 시드 사이에서는 표본 추출과 초기값이 함께 달랐다. 어떤 훈련 흐름 한 건이나 특정 가중치 하나가 실패의 원인인지는 이 분해로 단정할 수 없다.','',
        '[전 시드·서비스별 기여와 최다 오분류](failed_seed_services.csv) · [시드별 목표와 정확한 배포 비용](../factorized_control/RESULTS.md)']
(HERE/'FAILED_SEEDS.md').write_text('\n'.join(lines)+'\n')
