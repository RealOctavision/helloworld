"""Human-readable aggregation of all twenty already-locked predicted services."""
import csv
from pathlib import Path
import statistics
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
NAMES={"202504":"4월 XS","202505":"5월 XS","S_May":"5월 S","S_April":"신규 4월 S"}
def rows(path):return list(csv.DictReader(path.open()))
def main():
    sections=["# 5개 독립 교사에 대응하는 압축 학생의 혼합20 서비스별 F1",
              "아래는 모델 동결을 마친 뒤 계산한 기술통계다. 시드 301–305의 같은 서비스 F1을 단순평균했다. F1은 양성 클래스의 정밀도와 재현율의 조화평균이며 S 표본은 원래 서비스 빈도로 환산했다. n은 시드당 실제 관찰 양성 행 수다. 각 모델의 클래스별 P/R, 가중·원 TP/FP/FN 및 시드별 F1은 같은 폴더의 월별 services.csv에 있다. 전체 일반 Macro-F1에서 서비스 하나가 차지하는 기여는 표의 F1 차이를 20으로 나눈 값이다."]
    for pop,korean in NAMES.items():
        data=rows(PARENT/f"{pop}_services.csv")+rows(HERE/f"{pop}_services.csv")
        natural=rows(HERE/f"{pop}_metrics.csv")
        data=[d for d in data if d["subset"]=="all"]
        classes=list(dict.fromkeys(r["service"] for r in data))
        methods=("teacher","rank72_direct","rank72_KD","direct_recovery","trained_recovery")
        scores={};table=[]
        for name in classes:
            for arm in methods:
                rs=[r for r in data if r["service"]==name and r["arm"]==arm]
                assert len(rs)==5 and len(set(int(r["raw_n"]) for r in rs))==1
                scores[arm,name]=statistics.mean(100*float(r["f1"]) for r in rs)
            t,z,k,d,h=(scores[a,name] for a in methods)
            table.append("| "+" | ".join([name,rs[0]["raw_n"],*(f"{v:.2f}" for v in (t,z,k,d,h)),f"{d-z:+.2f}",f"{h-k:+.2f}",f"{t-h:+.2f}"])+" |")
        for arm in methods:
            nat=statistics.mean(100*float(v["natural"]) for v in natural if v["arm"]==arm and v["subset"]=="all")
            assert abs(statistics.mean(scores[arm,n] for n in classes)-nat)<1e-9
        sections.extend(["## "+korean,"| 서비스 | n | 교사 % | 직접 SVD % | 원 rank72 KD % | 직접+회복 % | rank72 KD+회복 % | 직접 경로 개선 %p | rank72 경로 개선 %p | 교사−rank72 KD+회복 %p |\n| "+" | ".join(["---"]*10)+" |\n"+"\n".join(table)])
    (HERE/"SERVICE_RESULTS.md").write_text("\n\n".join(sections)+"\n")
if __name__=="__main__":main()
