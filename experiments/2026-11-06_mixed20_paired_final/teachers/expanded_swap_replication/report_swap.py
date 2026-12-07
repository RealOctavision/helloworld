"""Build a concise, reproducible report with both seed series and each paired difference."""
import csv
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
EXP=OUT.parents[1]


def read(path):return json.loads(path.read_text())
def csvr(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def main():
    verified=read(OUT/'verification.json'); sel=read(OUT/'selection_lock.json'); tar=read(OUT/'target_manifest.json')['targets']
    primary={ (r['month'],r['policy']):r for r in csvr('paired_effects.csv') if r['split']=='school_full' and r['metric']=='natural_f1'}
    means={(r['month'],r['policy'],r['arm']):r for r in csvr('summary.csv') if r['split']=='school_full'}
    paired={(r['month'],r['policy'],r['seed']):r for r in csvr('paired_seeds.csv') if r['split']=='school_full'}
    pl={'fixed_T1':'T=1 고정','fixed_T2':'T=2 고정','fixed_T4':'T=4 고정','feb_per_seed':'2월 시드별 선택','feb_shared':'2월 교사별 공통 선택'}
    output=['# 새 5개 시드에서의 기존 M2·확대 301 교사 교체','',
        '기존 201~205 결과를 본 뒤 새 훈련 시드 206~210에서 같은 비교를 반복했다. 학생은 B(49,308개 계수), 1월 훈련 4,000개/2월 검증 4,000개, 초기값·순서·AdamW·50 epoch·1,600회 업데이트와 50:50 CE/KL(T²)로 고정했다. 원 교사는 각 새 4,000개에 맞춘 M2이고 확대 교사는 다섯 학생 모두 동일한 혼합20 다월 학습 301 체크포인트다. 각 온도의 학생은 별도로 처음부터 학습됐다. 기존 2×2의 M2 T1 학생 5개를 재사용하고 25개를 새로 학습했다.','','## 원래 학교 평가행 전체','',
        '일반 Macro-F1을 백분율로 표기했다. 차이는 같은 시드에서 확대 교사 학생−원래 M2 교사 학생(%p)이다. 201~205 차이는 원래 실험의 별도 값이고, 새 시드 5개와 합쳐 독립성이나 유의성을 높이는 데 쓰지 않았다. 95% 구간은 이 5개 학습 시드와 같은 월 내부의 일자 군집을 함께 재표집한 기술적 불확실성으로 해석한다.','','|월|온도 정책|206~210 M2 학생|206~210 확대 학생|대응 차이|양수 시드|대응 95% 구간|201~205 차이|','|---|---|---:|---:|---:|---:|---:|---:|']
    for m in ['202504','202505']:
        for p,text in pl.items():
            r=primary[m,p]; a,b=(float(means[m,p,s]['natural_f1']) for s in ('B_oldKD','B_newKD'))
            output.append(f"|{int(m[-2:])}월|{text}|{a:.3f}|{b:.3f}|{float(r['expanded_minus_old_pp']):+.3f}|{r['positive_seeds']}/5|[{float(r['paired_seed_day_95lo']):+.3f}, {float(r['paired_seed_day_95hi']):+.3f}]|{float(r['original_201_205_pp']):+.3f}|")
    output+=['','새 시드에서 확대 교사−기존 교사의 평균 차이는 T=1과 T=4에서 각각 이전 다섯 시드와 부호가 뒤집혔다. 반면 각 교사·시드가 2월에 고른 온도를 쓸 때에는 두 시드 집단 모두 두 달에서 확대 교사 학생이 평균적으로 나았다. 새 집단에서는 각 월 5개 중 4개 시드가 개선됐고 대응 구간은 두 달 모두 0을 포함했다. 특정 온도나 강한 교사의 보편적 우위를 주장하는 데에는 이 비교의 결과가 충분하지 않다.','','## 시드별 검증 선택과 대응 차이','','|시드|2월 선택 온도 M2/확대|4월 T1|5월 T1|4월 T4|5월 T4|4월 각자 2월 선택|5월 각자 2월 선택|','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in map(str,range(206,211)):
        q=sel['choices'][s]; diffs=[float(paired[m,p,s]['natural_f1_delta_pp']) for p in ('fixed_T1','fixed_T4','feb_per_seed') for m in ('202504','202505')];output.append('|'+f"{s}|{q['B_oldKD']}/{q['B_newKD']}|"+'|'.join(f'{v:+.2f}' for v in diffs)+'|')
    agg=read(EXP/'factorized_control/new_seed_replication/january_seed_overlap.json'); x=[r['expanded_fit_id_matches'] for r in tar.values()]; o=[r['historical_fit_prediction_comparison'] for r in tar.values()]; diff=max(float(r['max_abs_prob_difference']) for r in tar.values());
    output+=['','## 해석과 기록','',
        f"- 5개 새 훈련 세트의 합집합은 {agg['new_union_distinct_ids']:,}개 고유 ID다. 원래 201~205 훈련 세트와 겹치는 고유 ID는 {agg['union_overlap']:,}개다. 2월 검증과 4·5월 시험은 동일한 고정 표본인 만큼 시드 변화에 대한 보강이다. 두 시간대/두 사업자에서의 독립 재현으로 쓰지 않는다. 새 M2는 로컬 CPU에서 같은 원래 방식으로 새로 만든 교사이므로 과거 블록과의 차이에는 교사 구현 환경도 함께 들어간다.",
        f"- 확대 301이 직접 학습한 것으로 확인한 ID는 새 시드 4,000건 중 각각 {min(x):,}~{max(x):,}건이었다. 201~205에서 이미 생성한 표적과 같은 ID의 확률도 각 시드 {min(o):,}~{max(o):,}개에서 다시 비교했다. 최대 확률 절대 차이는 {diff:g}으로 확인됐다. 과제 라벨 예산이 더 큰 teacher301의 배포 성능이 높아도, B 학생에게 지식이 얼마나 전달되는지는 teacher301/원 M2와 온도 규칙에 조건부다.",
        '- 각 시드별 선택 규칙은 2월 일반 Macro-F1, 동률이면 낮은 정답 손실, 이른 epoch, 낮은 T다. `fixed_T` 행은 두 교사의 조건이 같고, `feb_per_seed`는 각 교사에 그 규칙을 별도로 적용한 결과다. `feb_shared`는 각 교사에 다섯 시드의 평균 검증으로 선택한 온도를 공통 적용했다. 4·5월 점수로 모델이나 온도를 다시 선택하지 않았다.',
        f"- 원래 4월 379,194건, 5월 365,258건을 사용했다. 이전 연구와 공통인 376,282건·362,336건은 `historical_common`으로 따로 집계했다. 전체·공통의 일반 F1/서비스 균등 F1/정확도 검증 {verified['ordinary_uniform_accuracy_sklearn_parity_checks']}개에서 sklearn 대비 최대 차이는 {verified['max_abs_metric_error_pp']:.2g}%p다. `per_seed.csv`는 시드별 절대 성능, `paired_seeds.csv`는 교사 교체 효과, `paired_effects.csv`는 원/새 시드 블록과 구간, `selection_lock.json`은 30개 체크포인트와 2월 선택, `target_design_lock.json` 및 `target_manifest.json`은 교사·입력과 T1 확률을 기록한다.",'','## 재현','','저장소 최상단에서 기존 환경을 사용한다. 이미 동결된 출력은 보존되므로 처음부터 재현하려면 새 사본에서 데이터·원 교사·factorial의 B_oldKD T1 체크포인트를 유지하고 이 보강 실험 출력만 새로 생성한다.','',
    '```sh','work=experiments/2026-11-06_mixed20_paired_final/teachers/expanded_swap_replication','py=research/2026-09-22_plan_support/.venv/bin/python','export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1','"$py" "$work/make_targets.py"','"$py" "$work/train_swap.py" freeze','"$py" "$work/train_swap.py" queue','"$py" "$work/score_swap.py" infer','"$py" "$work/score_swap.py" summary','"$py" "$work/report_swap.py"','```']
    (OUT/'README.md').write_text('\n'.join(output)+'\n')

if __name__=='__main__':main()
