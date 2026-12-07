"""Produce the initialization comparison from sealed checkpoints and paired result tables."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
NAMES={"M2":"M2 교사","D_CE":"교사 계승·짧은 CE","R_CE_20":"무작위·짧은 CE","D_KD":"교사 계승·짧은 KD","R_KD_20":"무작위·짧은 KD",
       "I_KD_50":"교사 계승·긴 KD","R_KD_50":"무작위·긴 KD"}
SETS=(("school_full","202504"),("school_full","202505"),("S_May","202505"))


def load_csv(path):
    with (HERE/path).open() as stream:return list(csv.DictReader(stream))


def main():
    ver=json.loads((HERE/"evaluation_verified.json").read_text()); assert ver["new_checkpoints"]==20 and ver["predictions"]==60
    summary={(r["split"],r["month"],r["arm"]):r for r in load_csv("summary.csv")}
    contrasts={(r["split"],r["month"],r["term"]):r for r in load_csv("contrasts.csv") if r["metric"]=="natural_f1"}
    kpis=defaultdict(list)
    for r in load_csv("kpi.csv"):kpis[r["split"],r["month"],r["arm"]].append(r)
    locked=json.loads((HERE/"training_lock.json").read_text())
    feb=[]
    for s in range(201,206):
        init=json.loads((HERE/f"runs/s{s}/initial.json").read_text())
        original=json.loads((HERE.parent/f"runs/s{s}/done.json").read_text())
        for name,val in (("R0",init["cold_val"]),("D0",init["inherited_val"])):
            feb.append(dict(arm=name,seed=s,epoch=0,feb_f1_pct=100*val["f1"],feb_ce=val["ce"]))
        for a in ("D_CE","D_KD"):
            item=original["outputs"][a]
            feb.append(dict(arm=a,seed=s,epoch=item["epoch"],feb_f1_pct=100*item["score"]["f1"],feb_ce=item["score"]["ce"]))
        for a,v in locked["outputs"][str(s)].items():
            feb.append(dict(arm=a,seed=s,epoch=v["epoch"],feb_f1_pct=100*v["selected_val"]["f1"],feb_ce=v["selected_val"]["ce"]))
    with (HERE/"february_checkpoints.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=feb[0]);writer.writeheader();writer.writerows(feb)
    lines=["# 교사 가중치를 물려받은 저랭크 학생과 무작위로 시작한 같은 학생",
        "", "각 데이터 시드 안에서 모델의 층·랭크·파라미터 수, 공개 IPT 구간 경계, 원래 학습 4,000건, 2월 검증, 배치 순서를 일치시켰다. 계승 학생은 해당 시드의 M2 가중치를 행렬 분해하고 교사 중간 출력을 이용해 보정한 상태에서 시작한다. 무작위 학생은 같은 그래프의 학습 파라미터를 새로 초기화했다. 따라서 이 비교가 재는 것은 임베딩·깊은 층·풀링·출력층·중간 출력 보정을 묶은 초기화 방식의 효과다. 개별 층 효과 및 공개 사전학습만의 효과는 분리하지 않았다.",
        "", "짧은 조건은 20 epoch, 학습률 0.0002, 워밍업 2 epoch다. 긴 조건은 50 epoch, 학습률 0.003, 워밍업 5 epoch다. 두 스케줄 이동은 기간·학습률·워밍업이 함께 바뀐다. CE는 정답 학습, KD는 같은 시드 M2의 T=2 소프트 정답과 CE를 절반씩 합한 학습이다. 매 조건에서 2월 Macro-F1으로 체크포인트를 정하고 5개 시드 전체를 잠근 뒤 시험했다. 4·5월은 앞선 탐색에서도 사용한 평가월이다.",
        "", "### 5개 시드 평균의 일반 Macro-F1 (%)", "",
        "|학생|학교 4월|학교 5월|별도 5월 S|4월 2%p·5배 통과|5월 통과|S 동일 기준|","|---|---:|---:|---:|---:|---:|---:|"]
    for a,label in NAMES.items():
        points=[float(summary[k+(a,)]["natural_f1_mean_pct"]) for k in SETS]
        hits=[str(sum(r["joint_pass"]=="True" for r in kpis[k+(a,)]))+"/5" if a!="M2" else "—" for k in SETS]
        lines.append(f'|{label}|'+ '|'.join(f'{v:.3f}' for v in points)+'|'+'|'.join(hits)+'|')
    lines+=["","### 같은 시드끼리 뺀 평균 차이 (%p)", "",
        "|앞 조건 − 뒤 조건|학교 4월 [95%]·양수 시드|학교 5월 [95%]·양수 시드|별도 5월 S [95%]·양수 시드|",
        "|---|---:|---:|---:|"]
    for a,b in [("D_CE","R_CE_20"),("D_KD","R_KD_20"),("I_KD_50","R_KD_50"),("R_KD_50","R_KD_20"),("I_KD_50","D_KD"),("R_KD_20","R_CE_20"),("D_KD","D_CE")]:
        cells=[]
        for k in SETS:
            r=contrasts[k+(f"{a} minus {b}",)]
            cells.append(f'{float(r["mean_pp"]):+.3f} [{float(r["crossed_seed_day_95low"]):+.2f}, {float(r["crossed_seed_day_95high"]):+.2f}] · {r["positive_seeds"]}/5')
        lines.append(f"|{NAMES[a]} − {NAMES[b]}|"+'|'.join(cells)+'|')
    lines+=["","각 구간은 동일 날짜·시드를 대응시켜 2,000회 교차 재표집한 탐색적 95%구간이다. 5월 S는 같은 달·같은 CESNET 망의 추가 추출 65,270건에 원래 표집 가중치를 적용했다. 표본 크기는 학교 4월 379,194건, 5월 365,258건이다. 2%p 목표의 기준은 교사 M2와의 동일 시드 일반 F1 차이, 5배 목표의 기준은 실제 학습 가능한 배포 파라미터 수다. 원래 목표를 판정하는 표본은 학교 4월이다.","","### 2월에 선택된 실제 epoch","","|가중치/조건|201|202|203|204|205|2월 평균 F1 (%)|","|---|---:|---:|---:|---:|---:|---:|"]
    for a in ("R0","D0","D_CE","R_CE_20","D_KD","R_KD_20","I_KD_50","R_KD_50"):
        arr=[r for r in feb if r["arm"]==a]
        n=NAMES.get(a,"무작위 초기값" if a=="R0" else "교사 계승 보정 초기값")
        lines.append(f'|{n}|'+ '|'.join(str(r["epoch"]) for r in arr)+f'|{mean([r["feb_f1_pct"] for r in arr]):.2f}|')
    lines+=["","### 산출물과 재현",
        "", "per_seed.csv와 paired_seeds.csv에 모든 시드·평가집합의 일반 및 서비스 균등 F1·정확도와 차이가 있다. summary.csv, contrasts.csv, kpi.csv에는 학교 전체·기존 공통 표본 및 S 5월의 집계, 대응 구간과 목표 판정이 있다. february_checkpoints.csv에는 초기 기준점 및 학습별 선택 epoch와 실제 검증 F1·CE가 있다. evaluation_verified.json에는 학교·S 예측과 독립 sklearn 비교 기록이 있다.",
        "", "원 체크포인트·입력이 있는 새 실험 사본에서 저장소 루트 기준 재현 명령은 다음과 같다.", "", "```sh",
        "py=research/2026-09-22_plan_support/.venv/bin/python",
        "d=experiments/2026-11-06_mixed20_paired_final/factorized_control/init_control",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
        '"$py" "$d/train_init.py" freeze','for s in 201 202 203 204 205; do "$py" "$d/train_init.py" fit --seed "$s"; done','"$py" "$d/train_init.py" seal',
        '"$py" "$d/assess_init.py" infer','"$py" "$d/assess_init.py" summarize','"$py" "$d/report_init.py"','```']
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()
