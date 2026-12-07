"""Render the experiment's primary evidence tables from the audited CSVs."""
from pathlib import Path
import csv
from statistics import mean

from readout import ARMS, HERE, HIST, MONTHS, SEEDS

def rows(stem):
    with (HERE/f"{stem}.csv").open(newline="") as f: return list(csv.DictReader(f))

def val(r,key):
    return float(r[key])

def main():
    points={(r["split"],r["month"],r["arm"],r["seed"]):r for r in rows("per_seed")}
    summaries={(r["split"],r["month"],r["arm"]):r for r in rows("summary")}
    comparisons={(r["month"],r["contrast"]):r for r in rows("paired_effects") if r["split"]=="school_full" and r["metric"]=="natural_f1"}
    sensitivities={(r["month"],r["contrast"]):r for r in rows("paired_seed_day_sensitivity")
                   if r["split"]=="school_full" and r["metric"]=="natural_f1"}
    kpis={(r["month"],r["arm"],r["seed"]):r for r in rows("school_kpi") if r["split"]=="school_full"}
    picked="B_oldKD"
    cost=rows("cpu_cost")
    lines=["# 혼합20 원래 예산의 패킷 위치·교사 비교",
           "",
           "평가 대상은 1월 서비스당 200개씩 정답 4,000개를 학습한 학생이다. 원래 학교 전체 4월 379,194개·5월 365,258개와 기존 후속 연구의 공통 4월 376,282개·5월 362,336개를 각각 평가했다. 새 학생 추론은 배포 모델당 전체 월별로 한 번씩 수행한 뒤 같은 예측에 공통 ID 마스크를 적용했다. 학교 주지표는 실제 빈도에서 계산한 일반 Macro-F1이다.",
           "",
           "A는 30패킷 전체의 같은 특징 평균을 세 구간에 복사하고 B는 앞·중간·끝 구간의 특징 평균을 사용한다. C는 A처럼 복사하되 패킷이 없는 구간만 0으로 둔다. 세 모드 모두 같은 49,308개 파라미터다. CE는 정답만, oldKD는 원 학교 M2, strictKD는 공개 사전학습 후 같은 4,000개의 과제 학습 라벨을 쓴 새 교사, newKD는 추가 라벨로 학습한 고정 301번 확장 교사의 예측을 섞은 학습이다. strict는 같은 알고리즘으로 다섯 시드의 4천개 표본을 각각 학습한 결과, expanded는 모든 학생이 공유하는 한 교사다.",
           "", "## 원래 전체 평가행의 시드별 점수",
           "", "각 셀은 4월 / 5월 일반 Macro-F1(%). 확대 교사는 다섯 학생이 같은 모델을 참조하므로 측정 한 쌍만 표시한다.",
           "", "| 모델 | 시드 201 | 202 | 203 | 204 | 205 | 5시드 평균 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ("M2","M3","M5","A_CE","A_oldKD","B_CE","B_oldKD","B_strictKD","B_newKD","C_lenCE","strict"):
        cells=[]
        for seed in SEEDS:
            cells.append(" / ".join(f'{val(points["school_full",m,arm,str(seed)],"natural_f1_pct"):.2f}' for m in MONTHS))
        cells.append(" / ".join(f'{val(summaries["school_full",m,arm],"natural_f1_mean_pct"):.2f}' for m in MONTHS))
        lines.append("| "+arm+" | "+" | ".join(cells)+" |")
    lines.extend(["", "고정 expanded 교사(301) 전체행 일반 F1은 "+" / ".join(f'{val(summaries["school_full",m,"expanded"],"natural_f1_mean_pct"):.2f}' for m in MONTHS)+"%.",
                  "", "## 동일 학생 크기에서의 대응 차이",
                  "", "증가가 좋은 방향이다. 씨드를 먼저 짝지은 뒤 평균했다. 괄호는 다섯 시드 중 증감이 양수인 수, 대괄호는 같은 월의 날짜와 다섯 시드를 함께 재표집한 탐색적 95% 범위다. 이 추가 감도 분석은 측정된 월·시드에서의 변동성을 기술하며 새로운 망의 보장 범위로 쓰지 않는다.",
                  "", "| 비교 · 단위 %p | 4월 평균 (양의 시드 수) [범위] | 5월 평균 (양의 시드 수) [범위] |","|---|---:|---:|"])
    selected=[("position_with_CE","정답 학습 학생의 위치 효과 B−A"),("position_with_old_KD","M2 증류 학생의 위치 효과 B−A"),
              ("KD_on_global","전체 평균 A 학생의 M2 증류−CE"),("KD_on_position","구간 평균 B 학생의 M2 증류−CE"),
              ("position_by_KD_interaction","위치에서의 증류 이득−전체 평균에서의 증류 이득"),
              ("strict_KD_vs_CE","같은 4천개 새 교사 KD−CE"),("expanded_KD_vs_CE","추가 라벨 교사 KD−CE"),
              ("strict_vs_original_KD","같은 4천개 새 교사 KD−M2 KD"),("expanded_vs_original_KD","추가 라벨 교사 KD−M2 KD"),
              ("length_occupancy_under_CE","유효 구간 여부를 추가한 C−A"),("localized_features_beyond_occupancy_CE","구간별 내용을 사용한 B−C")]
    for key,title in selected:
        cells=[]
        for m in MONTHS:
            r=comparisons[m,key];s=sensitivities[m,key]
            cells.append(f'{val(r,"delta_pp"):+.2f} ({r["seeds_positive"]}/5) [{val(s,"crossed_seed_day_low_pp"):+.2f}, {val(s,"crossed_seed_day_high_pp"):+.2f}]')
        lines.append("| "+title+" | "+" | ".join(cells)+" |")
    lines.extend(["", "같은 4천개의 교사 KD가 기존 교사 KD를 앞선 평균은 둘 다 양수지만, 5개 시드에 고르게 나타나지 않았다. 큰 추가 라벨 교사는 자체 점수가 훨씬 높아도 이 학생·4천개·고정 KD 설정에서는 기존 교사의 학생보다 다섯 시드 모두 낮았다. 특정 온도·손실·학생에 대한 관찰이다.",
                  "", "## 원래 두 가지 학교 목표",
                  "", "| 4월 주평가/5월 재평가 | 주모델 | M2−학생 일반 Macro-F1 | 2%p 이내 시드 | 파라미터 축소 | 두 기준 동시 통과 |","|---|---|---:|---:|---:|---|"])
    for m in MONTHS:
        rr=kpis[m,picked,"mean"]
        lines.append(f'| {m} | {picked} | {val(rr,"M2_minus_student_natural_pp"):.2f}%p | '+
            f'{sum(kpis[m,picked,str(s)]["reference_natural_loss_pass"]=="True" for s in SEEDS)}/5 | {val(rr,"shrink_vs_M2"):.2f}배 | 미달 |')
    lines.extend(["", "원 목표의 성능은 원래 M2를 기준으로 판단했다. 전체 라벨 예산이 같은 새 교사와 학생의 간격은 별도의 교사별 표에 분리했다. 추가 라벨 교사의 학생은 학생이 4천개만 받아도 그 교사의 추가 정보를 사용하므로 원 라벨 예산 달성 근거로 인정하지 않았다.",
                  "", "## 같은 CPU에서의 비용",
                  "", "| 모델 | 파라미터 | 가중치+버퍼 배포 파일 | 모델 단건 중앙값 | 단건 p95 |","|---|---:|---:|---:|---:|"])
    for arm in ("M2","A_CE","B_CE","B_oldKD","B_strictKD","B_newKD","C_lenCE"):
        rr=[r for r in cost if r["arm"]==arm]
        lines.append(f'| {arm} | {int(rr[0]["params"]):,} | {int(rr[0]["weight_package_bytes"]):,}B | {mean(val(r,"median_ms") for r in rr):.4f}ms | {mean(val(r,"p95_ms") for r in rr):.4f}ms |')
    lines.extend(["", "동일한 컴퓨터, CPU 1스레드·FP32·batch 1, 각 모델 128회 준비·1,000회 측정 후 시드별 지연 통계의 평균을 사용했다. 모델은 메모리의 첫 30패킷 입력에서 시작하며, 패킷 도착 대기·연결 수집·디스크 I/O는 별도다. 배포 크기는 동일 저장 양식의 가중치+버퍼이며 공용 코드·PyTorch와 옵티마이저는 제외한다. [자원 측정 원표](cpu_cost.csv)",
                  "", "## 확인할 자료",
                  "", "동결된 분석 정의는 [평가 규약](PROTOCOL.md)에 있다. [전체·공통 행의 자연/균등 F1 및 정확도](summary.csv), [모든 시드](per_seed.csv), [시드별 차이](paired_seed.csv), [날짜 대응 구간](paired_effects.csv), [시드·날짜 민감도](paired_seed_day_sensitivity.csv), [모든 모델의 KPI](school_kpi.csv), [각 학생과 실제 학습 교사의 격차](training_teacher_gaps.csv), [서비스별 정밀도·재현율](services.csv)을 확인할 수 있다."])
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main()
