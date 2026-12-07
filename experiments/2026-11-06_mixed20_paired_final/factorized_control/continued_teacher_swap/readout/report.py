"""Write an auditable Korean comparison without selecting either student on test."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE="I_KD_50";SUB="I_contTeacher_KD_50";M2="M2";STRONG="M2_KD_50"
SERIES={"201–205":range(201,206),"206–210":range(206,211)}
TAGS={"202504":"학교 4월","202505":"학교 5월","S_May":"별도 5월 S"}
def read(name):
    with (HERE/(name+".csv")).open(newline="") as f:return list(csv.DictReader(f))
def pick(table,**filters):
    return [r for r in table if all(r[k]==str(v) for k,v in filters.items())]
def one(table,**filters):
    rows=pick(table,**filters);assert len(rows)==1,filters
    return rows[0]
def fr(r,k):return float(r[k])
def main():
    summary=read("summary");effects=read("effects");kpi=read("kpi");joint=read("joint_by_seed");pairs=read("paired_deltas")
    verified=json.loads((HERE/"verification.json").read_text())
    lines=["# 강화 교사의 소프트 정답으로 장기 증류 학생을 다시 가르친 결과","",
        "원 교사 M2와, 같은 4천 건으로 1,600회 더 학습한 전체 크기 교사 M2_KD_50을 준비했다. 기존 학생과 교체 학생은 같은 시드의 같은 압축 초기 가중치(D0)에서 시작한다. 달라진 학습 입력은 T=2 소프트 정답을 출력한 교사다. 학습률·배치 순서·정답·업데이트 수·2월 선택 기준·배포 구조를 일치시켰다. 선택 epoch는 각 학생의 2월 결과로 결정한다.",
        "", "기존 두 교사와 기존 학생의 4월·5월·S 결과를 본 후에 설계한 비교다. 새 교체 학생 10개를 모두 잠근 뒤 세 자료에서 채점했다. 201–205와 206–210은 별도 5시드군이다. 4월·5월 일반 Macro-F1은 학교 자연 비율로, 같은 망의 5월 별도 S는 서비스별 역표집률로 계산했다. 각 표의 점수는 5개 모델 점수의 산술평균이고, +Δ는 강화 교사 정답을 쓴 학생이 높다는 뜻이다.",""]
    def true_count(group,tag,ref,stud):
        rr=pick(kpi,series=group,source=tag,subset="full",reference=ref,student=stud)
        return sum(r["seed"]!="mean" and r["joint_pass"]=="True" for r in rr)
    def metric(group,tag,model,key="natural_f1",sub="full"):
        return fr(one(summary,series=group,source=tag,arm=model,subset=sub),key)
    headline=[]
    for label in SERIES:
        delta=[fr(one(effects,series=label,source=t,subset="full",contrast=f"{SUB} minus {BASE}",metric="natural_f1"),"delta_pp") for t in TAGS]
        headline.append(label+"번에서 "+" / ".join(f"{v:+.2f}" for v in delta)+"%p")
    lines[2:2]=["강화 교사의 정답으로 바꾼 결과, 4월·5월·S의 평균 일반 Macro-F1 차이는 "+", ".join(headline)+"였다. 한 시드군에서 얻은 개선은 다른 시드군에서 재현되지 않았다. 두 군과 세 평가자료 각각에서 시드·날짜를 함께 재표집한 95% 구간은 0을 포함했다.",""]
    for g,seeds in SERIES.items():
        lines+=["## 학습 시드 "+g,"",
            "|자료|원 교사|강화 교사|기존 학생|교체 학생|교체−기존(%p)|개선 시드|","|---|---:|---:|---:|---:|---:|---:|"]
        for tag,name in TAGS.items():
            e=one(effects,series=g,source=tag,subset="full",contrast=f"{SUB} minus {BASE}",metric="natural_f1")
            cells="|".join(f"{metric(g,tag,a):.2f}" for a in (M2,STRONG,BASE,SUB))
            lines.append(f'|{name}|{cells}|{fr(e,"delta_pp"):+.2f}|{e["positive"]}/5|')
        lines+=["","**두 교사 기준의 목표 판정.** 격차는 교사 F1에서 학생 F1을 뺀 값이다. ‘통과’는 반올림 전 격차 ≤2%p이고 파라미터 수가 5배 이상 작은 경우다. 각 셀은 **기존 학생 → 교체 학생** 순서다.","",
            "|자료|원 교사 격차 (%p)|원 교사 통과|강화 교사 격차 (%p)|강화 교사 통과|",
            "|---|---:|---:|---:|---:|"]
        for tag,name in TAGS.items():
            fields=[]
            for ref in (M2,STRONG):
                rr=[one(kpi,series=g,source=tag,subset="full",reference=ref,student=a,seed="mean") for a in (BASE,SUB)]
                fields.append(" → ".join(f'{fr(r,"gap_pp"):+.2f}' for r in rr))
                fields.append(" → ".join(f"{true_count(g,tag,ref,a)}/5" for a in (BASE,SUB)))
            lines.append("|"+name+"|"+"|".join(fields)+"|")
        lines+=["","**월별 대응 차이와 불확실성.** 같은 시드의 같은 날짜 흐름을 함께 재표집한 2,000회 구간이다.","",
                "|자료|일반 F1 Δ (%p)|날짜 95% 구간|시드×날짜 95% 구간|균등 F1 Δ (%p)|정확도 Δ (%p)|",
                "|---|---:|---:|---:|---:|---:|"]
        for tag,name in TAGS.items():
            f=lambda kind:one(effects,series=g,source=tag,subset="full",contrast=f"{SUB} minus {BASE}",metric=kind)
            r=f("natural_f1")
            lines.append(f'|{name}|{fr(r,"delta_pp"):+.2f}|[{fr(r,"date_low"):+.2f}, {fr(r,"date_high"):+.2f}]|[{fr(r,"cross_low"):+.2f}, {fr(r,"cross_high"):+.2f}]|{fr(f("uniform_f1"),"delta_pp"):+.2f}|{fr(f("accuracy"),"delta_pp"):+.2f}|')
        lines+=["","**같은 시드에서 두 달을 모두 통과했는가.** 각 교사 열은 4월과 5월 두 곳 모두 통과한 경우만 ‘예’로 표시한다. 순서는 기존 학생 → 교체 학생이다.","",
              "|시드|4월 Δ (%p)|5월 Δ (%p)|S Δ (%p)|원 교사, 두 달|강화 교사, 두 달|","|---:|---:|---:|---:|---:|---:|"]
        for s in seeds:
            ds=[fr(one(pairs,series=g,source=t,subset="full",seed=s,contrast=f"{SUB} minus {BASE}"),"natural_f1") for t in TAGS]
            passes=[]
            for ref in (M2,STRONG):
                passes.append(" → ".join("예" if one(joint,series=g,reference=ref,student=a,seed=s)["April_and_May"]=="True" else "아니오" for a in (BASE,SUB)))
            lines.append("|"+str(s)+"|"+"|".join(f"{v:+.2f}" for v in ds)+"|"+"|".join(passes)+"|")
        lines.append("")
        for ref,title in ((M2,"원 교사"),(STRONG,"강화 교사")):
            hits=[r["seed"] for r in pick(joint,series=g,reference=ref,student=SUB) if r["April_and_May"]=="True"]
            lines.append(f'- 교체 학생의 {title} 기준 두 달 동시 통과는 {len(hits)}/5 ({", ".join(hits) if hits else "해당 시드 없음"}).')
        lines.append("")
    lines+=["## 표본과 해석 범위","",
           "학교 공식 평가 행은 4월 379,194개, 5월 365,258개다. 5월 S는 표집 가중치로 약 634,288건을 대표하는 실관측 65,270개다. 기존·교체 학생 간 행 및 가중치는 동일하다. 201–205는 기존 연구 공통행, 206–210은 다섯 1월 학습 및 2월 선택 자료와 ID/PPI가 겹치지 않는 행으로도 같은 표를 계산했다. 두 감도 분석의 제외 규칙은 서로 다르다.",
           "", "|시드군|학교 행 민감도|4월 교체−기존|5월 교체−기존|","|---|---|---:|---:|"]
    for g,sub,label in (("201–205","historical_common","기존 공통행"),("206–210","fit_val_clean","새 학습/검증 겹침 제거")):
        vals=[metric(g,t,SUB,sub=sub)-metric(g,t,BASE,sub=sub) for t in list(TAGS)[:2]]
        lines.append(f"|{g}|{label}|{vals[0]:+.2f}%p|{vals[1]:+.2f}%p|")
    lines+=["", "같은 배포 구조의 소프트 타깃 교체 효과는 학생끼리의 짝지은 차이로 읽는다. 강화 교사를 만드는 추가 학습은 증류 파이프라인의 별도 비용이다. 이번 비교는 이미 사용한 평가월에서의 사후 분석이며, 새 사업자망이나 다른 미래 월의 우월성을 확정하지 않는다. 평가 결과를 기준으로 시드를 제외하거나 학교 기준 교사를 바꾸지 않았다.",
        "", f'체크포인트 {verified["number_new_checkpoints"]}개·새 예측 파일 {verified["prediction_files"]}개를 행 ID·라벨·출처 해시로 검증했다. 교체 학생의 각 분할·시드별 일반·균등 F1·정확도 {verified["sklearn_metrics"]}개를 scikit-learn으로 재계산한 최대 절대차는 {verified["max_abs_pp"]:.2g}%p였다.',
        "", "[T=2 학습 목표 및 2월 선택](../TRAINING.md) · [시드별 원점수](per_seed.csv) · [대응 차이·구간](effects.csv) · [KPI와 시드평균](kpi.csv) · [두 달 동시 통과](joint_by_seed.csv) · [검산](verification.json)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main()
