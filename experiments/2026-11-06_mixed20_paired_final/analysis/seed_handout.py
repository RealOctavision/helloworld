"""Combine underlying per-seed tables without rounding before differences."""
import csv
from pathlib import Path
from statistics import mean

CAMP=Path(__file__).resolve().parents[1]
OUT=CAMP.parents[1]/"reports/2026-11-06_혼합20_최종실험/5시드_대조표.md"
SEEDS=range(201,206)
MONTHS=("202504","202505")
values={}
def load_source(name,modelkey="arm",policy=None):
    with (CAMP/name).open() as f:
        for r in csv.DictReader(f):
            if r["split"]!="school_full" or (policy and r["policy"]!=policy):
                continue
            key=(r[modelkey]+("_feb" if policy else ""),r["month"],int(r["seed"]))
            score=float(r["natural_f1_pct"])
            if key in values and values[key]!=score:
                raise ValueError(f"Input tables disagree for {key}")
            values[key]=score

def render_table(lines,columns,delta=False,seeds=SEEDS):
    lines.extend(["| 시드 | "+" | ".join(c[0] for c in columns)+" |",
                  "|---:|"+"---:|"*len(columns)])
    for seed in (*seeds, "평균"):
        row=[]
        for _,after,before in columns:
            def paired(m,s):
                v=values[after,m,s]
                return v-values[before,m,s] if before else v
            a=[mean(paired(m,s) for s in seeds) if seed=="평균" else paired(m,seed) for m in MONTHS]
            row.append(" / ".join(f"{n:+.2f}" if delta else f"{n:.2f}" for n in a))
        lines.append(f"| {seed} | "+" | ".join(row)+" |")
    lines.append("")

load_source("evaluation/per_seed.csv")
load_source("pretrained_control/per_seed.csv")
load_source("factorized_control/per_seed.csv")
load_source("teachers/temperature_sensitivity/per_seed.csv",modelkey="source",policy="feb_per_seed")
with (CAMP/"factorized_control/init_control/per_seed.csv").open() as f:
    for row in csv.DictReader(f):
        if row["split"]=="school_full" and row["arm"] in ("I_KD_50","R_KD_50"):
            values[row["arm"],row["month"],int(row["seed"])]=float(row["natural_f1_pct"])
with (CAMP/"teachers/target_generation_control/per_seed.csv").open() as f:
    for row in csv.DictReader(f):
        if row["source"] in MONTHS and row["arm"]=="B_strictInKD":
            values[row["arm"],row["source"],int(row["seed"])]=float(row["natural_f1"])
lines=["# 학교 원 5시드와 새 5시드에서 4월·5월을 어떻게 판정했나","",
       "모든 칸은 같은 훈련 시드의 **4월 / 5월** 순서다. 점수는 학교 전체행의 일반 Macro-F1(%), 차이는 %p다. 평균은 반올림 전 점수로 계산했다. 양수·음수 및 서식을 제외한 숫자는 원표에서 자동 집계했다.","","## 같은 학생에서 구간과 증류를 나눈 2×2",""]
render_table(lines,[("전체 평균 CE","A_CE",None),("전체 평균 M2 증류","A_oldKD",None),("구간 CE","B_CE",None),("구간 M2 증류","B_oldKD",None)])
lines.extend(["## 각 변경의 기여",""])
render_table(lines,[("정답 학생 위치 효과","B_CE","A_CE"),("증류 학생 위치 효과","B_oldKD","A_oldKD"),("전체 평균 학생 증류 효과","A_oldKD","A_CE"),("구간 학생 증류 효과","B_oldKD","B_CE")],True)
lines.extend(["## 같은 구간 학생에게 어느 교사가 더 유리했나","",
 "차이는 모두 해당 행의 같은 온도 선택 규칙에서 기존 M2로 학습한 학생 대비다. 확장 301은 추가 라벨·월을 본 하나의 교사를 5개 학생 시드가 공유한다. 그 자체의 성능은 78.54 / 77.44%였다. 원 5개 시드의 교사 점수는 아래 별도 표에 있다.",""])
render_table(lines,[("T=1 같은 예산−기존","B_strictKD","B_oldKD"),("T=1 확장−기존","B_newKD","B_oldKD"),("2월 선택 같은 예산−기존","B_strictKD_feb","B_oldKD_feb"),("2월 선택 확장−기존","B_newKD_feb","B_oldKD_feb")],True)
lines.extend(["## 원 교사와 후보 학생의 원점수",""])
render_table(lines,[("M2 원 교사","M2",None),("같은 예산 개선 교사","strict",None),("중간 M5","M5",None),("공개 1블록 KD","P_publicOldKD",None),("저랭크 4블록 KD","D_KD",None)])
lines.extend(["## 학교 목표를 같은 시드의 교사와 비교","",
              "아래 손실은 원 M2−학생. 음수는 학생이 원 교사보다 높음을 뜻한다. 각 학생은 파라미터 5배 축소 조건을 모두 충족하므로 손실이 2.00%p 이하이면 동시 통과다.",""])
render_table(lines,[("구간 증류, 14.11배","M2","B_oldKD"),("공개 1블록, 8.17배","M2","P_publicOldKD"),("심층 압축 CE, 5배","M2","D_CE"),("심층 압축 KD, 5배","M2","D_KD")],True)
lines.extend(["대표 구간 학생은 0/5 · 0/5, 공개 1블록 학생은 1/5 · 1/5, 심층 압축 CE는 3/5 · 3/5, 심층 압축 KD는 3/5 · 4/5가 두 목표를 충족했다. 학교 대표 학생과 결과를 본 후 설계한 압축 학생은 발표에서 구분한다.",
              "","[훈련·일반·균등·정확도 원표](../../experiments/2026-11-06_mixed20_paired_final/evaluation/per_seed.csv) · [증류 온도](../../experiments/2026-11-06_mixed20_paired_final/teachers/temperature_sensitivity/per_seed.csv) · [1블록](../../experiments/2026-11-06_mixed20_paired_final/pretrained_control/per_seed.csv) · [심층 압축](../../experiments/2026-11-06_mixed20_paired_final/factorized_control/school_kpi.csv)"])
lines.extend(["","## 같은 교사가 자기 학습행을 포함해 답할 때와 제외해 답할 때",""])
render_table(lines,[("M2 자기 포함","B_oldKD",None),("개선 교사 자기 포함","B_strictInKD",None),("개선 교사 자기 제외·교차예측","B_strictKD",None)])
lines.extend(["## 5배 압축한 동일 그래프에서 시작 가중치를 바꿨을 때",""])
render_table(lines,[("원 교사","M2",None),("무작위·긴 KD","R_KD_50",None),("계승·짧은 KD","D_KD",None),("계승·긴 KD","I_KD_50",None)])
render_table(lines,[("긴 일정의 가중치 이전 효과","I_KD_50","R_KD_50"),("장기 학생의 원 교사 대비 이득","I_KD_50","M2")],True)
lines.append("긴 일정의 교사 계승 학생이 원 2%p 손실 상한과 5배 파라미터 조건을 각각의 월에서 5/5 충족했다. 이는 20 epoch 결과를 본 뒤 실시한 추가 대조다.")
new=range(206,211)
def load_new(path, month_field="month", policy=None, split=None):
    with (CAMP/path).open() as source:
        for row in csv.DictReader(source):
            if row[month_field] not in MONTHS or (policy and row["policy"]!=policy) or (split and row["split"]!=split):
                continue
            model=row["arm"]+("_feb" if policy else "")
            values[model,row[month_field],int(row["seed"])]=float(row["natural_f1"])
load_new("factorial_replication/per_seed.csv")
load_new("teachers/strict_swap_replication/per_seed.csv")
load_new("teachers/expanded_swap_replication/per_seed.csv",policy="feb_per_seed",split="school_full")
load_new("factorized_control/new_seed_replication/long_control/readout/per_seed.csv",month_field="source",split="full")
lines.extend(["","## 새 시드 206–210에서 주효과·교사·원 목표를 재현한 성적","",
              "원래 201–205의 4·5월 결과를 확인한 뒤 같은 달의 새 학습 시드를 분리해 평가했다. 두 묶음의 평균을 합쳐 보고하지 않는다.",""])
render_table(lines,[("전체 평균 CE","A_CE",None),("전체 평균 KD","A_oldKD",None),("구간 CE","B_CE",None),("구간 KD","B_oldKD",None)],seeds=new)
render_table(lines,[("구간 위치 효과 (CE)","B_CE","A_CE"),("구간 학생 KD 효과","B_oldKD","B_CE"),("동일예산 교사 자기 제외−M2","B_strictKD","B_oldKD"),("동일예산 교사 자기 포함−M2","B_strictInKD","B_oldKD"),("2월 온도 선택 확장−M2","B_newKD_feb","B_oldKD_feb")],True,new)
render_table(lines,[("새 원 교사","M2",None),("새 짧은 학생","D_KD",None),("새 긴 학생","I_KD_50",None)],seeds=new)
render_table(lines,[("원 교사−짧은 학생","M2","D_KD"),("원 교사−긴 학생","M2","I_KD_50")],True,new)
lines.append("짧은 학생은 원 목표를 두 달 각각 2/5, 긴 학생은 5/5에서 통과했다. 실제로 긴 학생이 원 교사보다 높았던 시드는 4월 4/5, 5월 3/5였다. [새 시드별 원자료](../../experiments/2026-11-06_mixed20_paired_final/factorized_control/new_seed_replication/long_control/readout/RESULTS.md)")
continued_old="factorized_control/init_control/full_teacher_continuation"
continued_new="factorized_control/new_seed_replication/full_teacher_continuation/readout"
with (CAMP/continued_old/"per_seed.csv").open() as source:
    for row in csv.DictReader(source):
        if row["split"]=="school_full" and row["arm"] in ("M2_KD_50","I_CE_50"):
            values[row["arm"],row["month"],int(row["seed"])]=float(row["natural_f1_pct"])
load_new(continued_new+"/per_seed.csv",month_field="source",split="full")
lines.extend(["","## 큰 교사에도 같은 추가 학습 기회를 주면","","모든 모델은 그 시드의 1월 4,000개에서 출발했다. 추가 학습 교사와 장기 학생은 같은 원 M2의 출력으로 최대 1,600회 학습하고 2월에서 선택했다. 아래 ‘격차’는 큰 교사−작은 학생이다. 작을수록 좋고 음수면 학생이 앞선다.",""])
for seeds in (SEEDS,new):
    lines.extend([f"### {seeds[0]}–{seeds[-1]}",""])
    models=[("원 교사","M2",None),("추가 학습 교사","M2_KD_50",None)]
    if seeds==SEEDS:
        models.append(("장기 학생·정답만","I_CE_50",None))
    models.append(("장기 학생·정답+증류","I_KD_50",None))
    render_table(lines,models,seeds=seeds)
    render_table(lines,[("원 교사 기준 격차","M2","I_KD_50"),("추가 학습 교사 기준 격차","M2_KD_50","I_KD_50")],delta=True,seeds=seeds)
    for arm,label in (("M2","원 교사"),("M2_KD_50","추가 학습 교사")):
        passed=[{s for s in seeds if values[arm,m,s]-values["I_KD_50",m,s]<=2} for m in MONTHS]
        lines.append(f"{label} 기준 동시 통과는 4월 {len(passed[0])}/5, 5월 {len(passed[1])}/5, 두 달 다 통과한 시드는 {len(passed[0]&passed[1])}/5다. 각 시드의 파라미터 축소는 모두 5배 이상이다.")
    lines.append("")
lines.append(f"[원 시드 추가 학습 원표](../../experiments/2026-11-06_mixed20_paired_final/{continued_old}/RESULTS.md) · [새 시드 추가 학습 원표](../../experiments/2026-11-06_mixed20_paired_final/{continued_new}/RESULTS.md)")
swap="factorized_control/continued_teacher_swap/readout"
arm="I_contTeacher_KD_50"
inherited="factorized_control/strengthened_weight_inheritance/readout"
strong_arm="I_strongWeights_KD_50"
for folder,model in ((swap,arm),(inherited,strong_arm)):
    with (CAMP/folder/"per_seed.csv").open() as source:
        for row in csv.DictReader(source):
            if row["arm"]==model and row["subset"]=="full" and row["source"] in MONTHS:
                values[model,row["source"],int(row["seed"])]=float(row["natural_f1"])
lines.extend(["","## 같은 5배 압축 학생에 가르치는 교사만 바꾼 사후 대조","",
              "각 학생의 1월 4,000개·시작 가중치·학습률·배치와 2월 선택을 일치시켰다. 원래 선택한 학생과 추가 학습 교사에 대한 결과를 먼저 본 뒤 제안한 후속 실험이다.",""])
for seeds in (SEEDS,new):
    lines.extend([f"### {seeds[0]}–{seeds[-1]}",""])
    render_table(lines,[("원 교사가 가르친 학생","I_KD_50",None),("강화 교사가 가르친 학생",arm,None)],seeds=seeds)
    render_table(lines,[("학생의 변화",arm,"I_KD_50"),("원 교사−교체 학생","M2",arm),("강화 교사−교체 학생","M2_KD_50",arm)],delta=True,seeds=seeds)
lines.append(f"[각 교사 기준의 양월 동시 통과와 교사 교체 원표](../../experiments/2026-11-06_mixed20_paired_final/{swap}/RESULTS.md)")
lines.extend(["","## 같은 강화 교사의 확률을 쓰면서 중간 가중치의 출처를 바꾼 사후 대조","",
              "두 학생 모두 강화 교사의 같은 확률을 받는다. 기존 학생은 원 M2, 새 후보는 강화 M2의 중간 가중치와 보정 반응을 받아 시작했다. 시드별 각 층 랭크·학생 크기·640개 보정 행·1월 표본·배치·학습 일정은 같다.",""])
for seeds in (SEEDS,new):
    lines.extend([f"### {seeds[0]}–{seeds[-1]}",""])
    render_table(lines,[("원 계승·원 교사 표적","I_KD_50",None),("원 계승·강화 교사 표적",arm,None),("강화 계승·강화 교사 표적",strong_arm,None)],seeds=seeds)
    render_table(lines,[("계승 출처 변경",strong_arm,arm),("원 교사−새 후보","M2",strong_arm),("강화 교사−새 후보","M2_KD_50",strong_arm)],delta=True,seeds=seeds)
lines.append(f"[학교 원 기준과 강화 기준의 동시 통과 원표](../../experiments/2026-11-06_mixed20_paired_final/{inherited}/RESULTS.md)")
OUT.write_text("\n".join(lines)+"\n")
