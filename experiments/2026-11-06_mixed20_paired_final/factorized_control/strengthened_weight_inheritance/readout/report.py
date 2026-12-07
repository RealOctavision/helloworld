"""Generate the primary paired result for both frozen five-seed blocks."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = {"201–205": range(201,206), "206–210": range(206,211)}
T = {"202504":"학교 4월", "202505":"학교 5월", "S_May":"별도 5월 S"}
M,B = "M2","M2_KD_50"
OLD, SOFT, BOTH = "I_KD_50","I_contTeacher_KD_50","I_strongWeights_KD_50"
STUDENTS = (OLD,SOFT,BOTH)

def read(name):
    with (HERE / (name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))
def select(rows,**filters):
    return [r for r in rows if all(r[k] == str(v) for k,v in filters.items())]
def one(rows,**filters):
    matches = select(rows,**filters)
    assert len(matches) == 1, filters
    return matches[0]
def nums(rows, key, signed=False):
    return " → ".join(format(float(r[key]), "+.2f" if signed else ".2f") for r in rows)

def main():
    sums, eff, kp, joint, pairs = [read(k) for k in ("summary","effects","kpi","joint_by_seed","paired_deltas")]
    checks = json.loads((HERE/"verification.json").read_text())
    def effect(g,t,a,b,metric="natural_f1",sub="full"):
        return one(eff,series=g,source=t,subset=sub,contrast=f"{a} minus {b}",metric=metric)
    def count(g,t,r,a):
        return sum(k["seed"] != "mean" and k["joint_pass"] == "True"
                   for k in select(kp,series=g,source=t,subset="full",reference=r,student=a))
    lines = ["# 강화 교사의 중간층 가중치까지 압축해 넘겼을 때", "",
        "같은 시드에서 세 작은 모델을 비교했다. **A**는 원 교사의 가중치와 소프트 정답을 쓴 학생이고, **B**는 소프트 정답만 강화 교사의 것으로 바꾼 학생이다. **C**는 B와 같은 강화 교사의 소프트 정답을 쓰되, 출발할 때 강화 교사의 가중치로 압축한 학생이다. B와 C는 16개 합성곱 위치의 압축 차수, 압축 보정에 사용한 같은 640건, 1월 학습 4,000건, 배치와 업데이트 1,600회, 2월 선택 규칙과 최종 배포 구조가 같다. 640건은 1월 학습 4,000건에 포함된다.",
        "", "B→C가 이 실험이 직접 판별하려는 변화다. 여기서 옮기는 것은 압축 중간층뿐 아니라 새 출발점에 속한 임베딩·출력층·정규화 상태까지다. 개별 층 하나의 효과로 해석할 수 있는 비교는 아니다. A→C는 표적과 초기 가중치를 함께 바꾼 변화다. A·B와 두 교사의 시험 결과를 본 뒤 계획한 후속 비교이며, C는 10개 모두 2월에서 선정한 뒤 4월·5월·S를 채점했다.", ""]
    contrasts = [effect(group, tag, BOTH, SOFT) for group in G for tag in T]
    if all(float(r["delta_pp"]) < 0 and int(r["positive"]) == 2 and
           float(r["cross_low"]) <= 0 <= float(r["cross_high"]) for r in contrasts):
        lines[2:2] = ["**강화 교사의 가중치로 학생을 초기화해도 평균 Macro-F1은 오르지 않았다.** 두 시드군의 학교 4월·5월과 별도 5월 S 여섯 비교에서 모두, 같은 강화 교사의 정답으로 학습한 학생보다 평균이 낮았다. 각 비교에서 다섯 시드 중 둘은 개선됐고, 시드와 날짜를 함께 바꿔 계산한 95% 구간은 모두 0을 포함했다. 강화 교사 가중치를 반드시 물려줘야 한다는 근거는 이번 조건에서 얻지 못했다.", ""]
    for g,seeds in G.items():
        lines += [f"## 학습 시드 {g}", "",
            "|자료|원 교사|강화 교사|A 기존 학생|B 정답 교체|C 정답·가중치 교체|C−B %p|개선 시드|시드×날짜 95% 구간|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t,label in T.items():
            values = [one(sums,series=g,source=t,subset="full",arm=a) for a in (M,B,OLD,SOFT,BOTH)]
            r = effect(g,t,BOTH,SOFT)
            lines.append("|"+label+"|"+"|".join(f'{float(x["natural_f1"]):.2f}' for x in values)
                +f'|{float(r["delta_pp"]):+.2f}|{r["positive"]}/5|[{float(r["cross_low"]):+.2f}, {float(r["cross_high"]):+.2f}]|')
        lines += ["","|자료|B−A 소프트 정답 %p|C−A 두 변화 %p|C−A 시드×날짜 95% 구간|C−B 균등 F1 %p|C−B 정확도 %p|","|---|---:|---:|---:|---:|---:|"]
        for t,label in T.items():
            r = effect(g,t,BOTH,OLD)
            x = float(effect(g,t,SOFT,OLD)["delta_pp"])
            u = float(effect(g,t,BOTH,SOFT,"uniform_f1")["delta_pp"])
            a = float(effect(g,t,BOTH,SOFT,"accuracy")["delta_pp"])
            lines.append(f'|{label}|{x:+.2f}|{float(r["delta_pp"]):+.2f}|[{float(r["cross_low"]):+.2f}, {float(r["cross_high"]):+.2f}]|{u:+.2f}|{a:+.2f}|')
        lines += ["", "학교의 통과 조건은 원 교사 일반 Macro-F1에서 학생 점수를 뺀 격차가 2%p 이내이고 파라미터가 5배 이상 작은 경우다. 강화 교사를 기준으로 쓴 별도 비교도 같은 문턱으로 표시했다. 아래 각 칸은 **A → B → C** 순서다.", "",
            "|자료|원 교사 평균 격차 %p|원 교사 통과|강화 교사 평균 격차 %p|강화 교사 통과|", "|---|---:|---:|---:|---:|"]
        for t,label in T.items():
            cells = []
            for ref in (M,B):
                rows = [one(kp,series=g,source=t,subset="full",seed="mean",reference=ref,student=a) for a in STUDENTS]
                cells.extend([nums(rows,"gap_pp",True)," → ".join(f"{count(g,t,ref,a)}/5" for a in STUDENTS)])
            lines.append("|"+label+"|"+"|".join(cells)+"|")
        lines += ["", "|시드|4월 C−B|5월 C−B|S C−B|원 교사 두 달 동시 A/B/C|강화 교사 두 달 동시 A/B/C|",
            "|---:|---:|---:|---:|---:|---:|"]
        for s in seeds:
            d = [float(one(pairs,series=g,source=t,subset="full",contrast=f"{BOTH} minus {SOFT}",seed=s)["natural_f1"]) for t in T]
            passes = [" / ".join("통과" if one(joint,series=g,reference=ref,student=a,seed=s)["April_and_May"]=="True" else "미달" for a in STUDENTS) for ref in (M,B)]
            lines.append("|"+str(s)+"|"+"|".join(f"{v:+.2f}" for v in d)+"|"+"|".join(passes)+"|")
        for ref,title in ((M,"원 교사"),(B,"강화 교사")):
            hits = [int(r["seed"]) for r in select(joint,series=g,reference=ref,student=BOTH,April_and_May="True")]
            lines.append(f'\n- {title} 기준 C의 4·5월 동시 통과는 {len(hits)}/5 ({", ".join(map(str,hits)) if hits else "해당 없음"}).')
        lines += [""]
    lines += ["## 표본·검산", "",
        "4월 379,194행, 5월 365,258행의 자연 빈도 Macro-F1을 사용했다. S의 65,270개 실관측은 같은 망에서 확보한 별도 5월 표본이며 역표집률로 보정했다. 시드군별 평균은 각 시드에서 구한 점수의 단순 평균이다. 2,000회 시드·날짜를 함께 또는 날짜만 짝지어 재표집한 구간을 별도로 저장했다. 각 시드군의 시드 수가 다섯 개이고, 여러 비교에 대한 구간 보정은 적용하지 않았다.", "",
        "|시드군|겹침 처리|4월 C−B|5월 C−B|", "|---|---|---:|---:|"]
    for g,sub,name in (("201–205","historical_common","기존 공통행"),("206–210","fit_val_clean","해당 5개 1월 학습과 공통 2월 선택 노출 제외")):
        ds = [float(effect(g,t,BOTH,SOFT,sub=sub)["delta_pp"]) for t in ("202504","202505")]
        lines.append(f"|{g}|{name}|{ds[0]:+.2f}%p|{ds[1]:+.2f}%p|")
    lines += ["",f'새 학생 10개와 원시 예측 파일 30개를 체크포인트·평가 입력 파일·행 ID·라벨 SHA로 검증했다. 새 학생의 일반·균등 F1과 정확도 {checks["sklearn_metrics"]}개를 scikit-learn으로 대조한 최대 절대차는 {checks["max_abs_pp"]:.2g}%p였다.',
        "", "[학습 설계](../TRAINING.md) · [시드별 점수](per_seed.csv) · [짝지은 효과와 구간](effects.csv) · [개별 KPI](kpi.csv) · [4·5월 동시 통과](joint_by_seed.csv) · [검산](verification.json)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")

if __name__ == "__main__":
    main()
