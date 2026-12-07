"""Build the blind Saturday readout and check the two F1 definitions against sklearn."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import f1_score, accuracy_score

HERE=Path(__file__).resolve().parent
SAT=HERE.parent
VINT=SAT.parent
SEEDS=(301,302)
ARMS={
    'raw_teacher':'원 교사', 'marginal_teacher':'교사 · 빈도 보정', 'residual_teacher':'교사 · 출력 잔차 보정',
    'raw_student':'원 학생', 'marginal_student':'학생 · 빈도 보정', 'residual_student':'학생 · 출력 잔차 보정',
    'head_ce':'A · 출력층 CE', 'block_ce':'B · 마지막 CNN·출력층 CE', 'block_kd':'C · 같은 층의 KD',
    'midpoint':'원 학생과 B의 가중치 중간값', 'replay':'과거 입력에서 부모 출력 보존',
}


def load(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    summary=json.loads((HERE/'scored.json').read_text())
    scores={(int(r['seed']),r['arm']):r for r in load(HERE/'scores.csv')}
    effects={(r['seed'],r['a'],r['b'],r['metric']):r for r in load(HERE/'contrasts.csv')}
    cells={(int(r['seed']),r['arm'],r['service']):r for r in load(HERE/'services.csv')}
    direct_errors=[]
    with np.load(SAT/'all_predictions.npz') as pred, np.load(SAT/'target_labels.npz') as truth:
        valid=truth['y']>=0
        y=truth['y'][valid].astype(int)
        w=1/np.bincount(y)[y]
        present=np.unique(y)
        for (s,a),row in scores.items():
            p=pred[f'{a}_s{s}'][valid]
            for m,score in [('sample_accuracy',accuracy_score(y,p)),
                            ('sample_macro_f1',f1_score(y,p,labels=present,average='macro',zero_division=0)),
                            ('uniform_macro_f1',f1_score(y,p,labels=present,average='macro',sample_weight=w,zero_division=0))]:
                direct_errors.append(abs(float(row[m])-100*score))
    assert max(direct_errors)<1e-8
    old=defaultdict(list)
    for r in load(VINT/'local_followup/all.csv'):
        old[r['arm']].append(100*float(r['uniform']))
    for r in load(VINT/'preserve_source_only/scores_two_seeds.csv'):
        if r['panel']=='W47' and r['subset']=='strict' and r['arm'] in ('midpoint','replay'):
            old[r['arm']]=[float(r['uniform'])]
    def value(a,m): return mean(float(scores[s,a][m]) for s in SEEDS)
    def joint_effect(a,b,m,sd='mean'):
        r=effects[str(sd),a,b,m]
        return f"{float(r['delta_pp']):+.2f} [{float(r['hour_q025']):+.2f}, {float(r['hour_q975']):+.2f}]"
    def split_effect(a,b,m):return ' / '.join(f"{float(effects[str(s),a,b,m]['delta_pp']):+.2f}" for s in SEEDS)
    inside=summary['closed_set_rows']; outside=summary['out_of_scope_rows']; observed=summary['observed_scope_classes']
    report=[
        '# 2022년 11월 12일 토요일 · 동결 후 분리 채점', '',
        f"토요일 100,000흐름에 대한 11개 방법 × 2개 시드 예측 파일과 입력·가중치의 해시를 확인한 뒤 처음 정답을 열었다. "
        f"APP 이름이 혼합20에 해당한 **{inside:,}흐름·{observed}종**을 채점했다. 나머지 **{outside:,}흐름·{summary['out_of_scope_truth_names']}종**은 "
        "모든 모델에 동일하게 폐쇄형 점수의 분모에서 제외했다. W44 일요일 원 판독 1,024건, 그중 혼합20 적합 678건은 양 시드와 적응 방법이 공유했다. 토요일 학습·선택에 쓴 라벨은 0건이다.", '',
        '| 모델 | 토요일 표본 Macro-F1 | 토요일 서비스 균등 Macro-F1 | 토요일 표본 정확도 | 기사용 W47 균등 Macro-F1 |',
        '|---|---:|---:|---:|---:|',
    ]
    for a,title in ARMS.items():
        hist=f'{mean(old[a]):.2f}' if old[a] else '—'
        report.append(f"| {title} | {value(a,'sample_macro_f1'):.2f} | {value(a,'uniform_macro_f1'):.2f} | {value(a,'sample_accuracy'):.2f} | {hist} |")
    report+=['','표는 두 모델 시드의 평균(%)이다. 두 환경의 평가행 표집 방식과 실제 서비스 비중이 달라 W47과의 비교는 서비스 균등 지표에 한정했다. W47의 빈도 보정 점수도 같은 모델·같은 구매 라벨의 결과다. 배포망의 일반 빈도와 정밀도는 복원할 수 없다.', '',
             '| 동일한 흐름에서의 차이 | 시드 301 / 302 균등 (%p) | 평균 균등 [시간 95% 구간] | 평균 표본 Macro-F1 [시간 95% 구간] |',
             '|---|---:|---:|---:|']
    for a,b,label in [('block_ce','head_ce','B − A · 마지막 CNN 추가'),('block_kd','block_ce','C − B · 같은 층에서 KD'),('block_ce','raw_student','B − 원 학생'),
                      ('midpoint','block_ce','가중치 중간값 − B'),('replay','block_ce','부모 출력 보존 − B'),('residual_teacher','block_ce','보정 교사 − B'),
                      ('residual_teacher','replay','보정 교사 − 부모 출력 보존 학생'),('raw_teacher','replay','원 교사 − 부모 출력 보존 학생')]:
        report.append(f"| {label} | {split_effect(a,b,'uniform_macro_f1')} | {joint_effect(a,b,'uniform_macro_f1')} | {joint_effect(a,b,'sample_macro_f1')} |")
    report+=['',f"구간은 같은 날짜의 {len(summary['hour_clusters'])}개 시각(HH)을 모든 시드·모델에 함께 복원추출한 차이의 2.5·97.5 분위수다. "
                  f"4,000회 중 {summary['paired_hour_draws_used']:,}회를 사용했다. 11월 12일 23시는 공개 원 멤버의 TIME_FIRST에서도 0건이었다. "
                  "시각은 원 문자열을 그대로 읽었다. 이 구간은 하루 안의 시간대 변동을 나타낸다. 날짜·기관 또는 새로운 구매표·학습 시드가 바뀔 때의 범위는 별도다. [원 파일 시간 분포](../published_hours.json)",'',
             '**서비스별 차이.** 아래는 같은 20종을 사후에 비교해 변화가 가장 큰 서비스와 작은 서비스를 고른 기술 통계다. 각 서비스의 진짜 표본 수는 시드와 모델이 달라도 같다.']
    for a,b in [('block_ce','head_ce'),('replay','block_ce')]:
        v={name:mean(float(cells[s,a,name]['uniform_f1_pct'])-float(cells[s,b,name]['uniform_f1_pct']) for s in SEEDS)
           for name in summary['support'] if summary['support'][name]}
        sorted_names=sorted(v,key=v.get)
        extremes=[*sorted_names[-2:][::-1],*sorted_names[:2]]
        details=' · '.join(f"{name} {v[name]:+.2f}%p(실제 {summary['support'][name]:,}건)" for name in extremes)
        report.append(f"- {ARMS[a]} − {ARMS[b]}의 서비스별 균등 F1 변화는 {details}였다.")
    report+=['','**주장의 범위.** 같은 CESNET의 관측하지 않은 토요일 한 날이다. 이 날짜는 11월 6일 구매일 뒤, 11월 13일 첫 결과보다 하루 앞이다. '
             '최종 모델은 11월 14~20일 W46 공개 사전학습과 2024~25년 과제 자료에 노출됐다. 당시 현장에서 미래를 예측한 결과로 해석할 수 없다. '
             'W47에서의 후향 비교, 다른 기관에서의 시험 및 학교의 일반 Macro-F1 2%p 목표는 각각 별도로 판정한다.', '',
             '[채점 전 봉인 영수증](pre_disclosure.json) · [채점 분모·겹침 검산](scored.json) · [22개 시드별 원점수](scores.csv) · '
             '[모든 격차와 시간 구간](contrasts.csv) · [서비스별 지지량·P/R/F1](services.csv) · [시간별 표본](hours.csv) · [독립식 재계산](verification.json)']
    out=HERE/'RESULTS.md'
    out.write_text('\n'.join(report)+'\n')
    (HERE/'verification.json').write_text(json.dumps({'metrics_checked_against_sklearn':len(direct_errors),
        'maximum_absolute_percentage_point_error':max(direct_errors),'row_mask':'exact same 20 service names, outside excluded',
        'scored_sha256':sha(HERE/'scored.json'),'report_sha256':sha(out)},indent=2)+'\n')


if __name__=='__main__':
    main()
