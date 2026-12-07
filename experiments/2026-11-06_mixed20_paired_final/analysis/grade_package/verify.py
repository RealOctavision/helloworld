"""Recalculate the Korean capstone grade table from aggregate confusion counts only."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def measurements(entry, expected_support):
    cm = entry["confusion"]
    n = len(expected_support)
    if len(cm) != n or any(len(row) != n or any(type(v) is not int or v<0 for v in row) for row in cm):
        raise ValueError("Invalid confusion counts")
    if list(map(sum,cm)) != expected_support:
        raise ValueError("Support mismatch")
    f1 = []
    for i,row in enumerate(cm):
        denom = sum(row)+sum(c[i] for c in cm)
        f1.append(200*row[i]/denom if denom else 0.)
    return mean(f1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", action="store_true", help="Also show all paired scores and losses.")
    args = parser.parse_args()
    raw = (HERE/"counts.json").read_bytes()
    expected_sha = (HERE/"SHA256.txt").read_text().split()[0]
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("counts.json SHA-256 does not match")
    payload = json.loads(raw)
    index = {}
    for entry in payload["entries"]:
        key = (entry["seed"],entry["model"],entry["month"])
        if key in index:
            raise ValueError("Repeated experiment")
        index[key] = (measurements(entry,payload["supports"][entry["month"]]),entry["parameters"])
    for name, seeds in payload["series"].items():
        models = sorted({k[1] for k in index if k[0] in seeds})
        print(f"\n{name}  ·  시드 {seeds[0]}–{seeds[-1]}  ·  학교 전체행 일반 Macro-F1(%)")
        print(f"{'model':22} {'4월':>10} {'5월':>10}    2%p·5배 통과(4월/5월)")
        for model in models:
            means, passes = [], []
            for month in payload["supports"]:
                records = [index[seed,model,month] for seed in seeds]
                teachers = [index[seed,"M2",month] for seed in seeds]
                gaps = [t[0]-s[0] for t,s in zip(teachers,records)]
                means.append(mean(s[0] for s in records))
                passes.append(sum(g<=2 and t[1]>=5*s[1] for g,t,s in zip(gaps,teachers,records)))
            grade = f"{passes[0]}/{len(seeds)} · {passes[1]}/{len(seeds)}"
            if model == "M2":
                grade = "비교 기준"
            elif model == "M2_KD_50":
                grade = "추가학습 교사 기준"
            elif model.startswith("B_newKD"):
                grade += " (추가 라벨 교사)"
            print(f"{model:22} {means[0]:10.4f} {means[1]:10.4f}    {grade}")
            if args.seeds:
                for seed in seeds:
                    print("  ",seed,"  ".join(f"{m}: {index[seed,model,m][0]:.4f} (교사−학생 {index[seed,'M2',m][0]-index[seed,model,m][0]:+.4f}pp)" for m in payload["supports"]))
        for target, base in (("B_CE","A_CE"),("B_oldKD","A_oldKD"),("A_oldKD","A_CE"),
                             ("B_oldKD","B_CE"),("B_strictInKD","B_strictKD"),("B_newKD_feb","B_oldKD_feb"),
                             ("I_KD_50","M2"),("I_KD_50","R_KD_50"),("I_KD_50","I_CE_50"),
                             ("I_KD_50","M2_KD_50"),("I_contTeacher_KD_50","I_KD_50"),
                             ("I_strongWeights_KD_50","I_contTeacher_KD_50")):
            if target in models and base in models:
                txt=[]
                for m in payload["supports"]:
                    diffs=[index[s,target,m][0]-index[s,base,m][0] for s in seeds]
                    txt.append(f"{mean(diffs):+.4f}pp ({sum(d>0 for d in diffs)}/{len(seeds)})")
                print(f"  {target} − {base}: "+" / ".join(txt))
        for student in ("I_KD_50","I_contTeacher_KD_50","I_strongWeights_KD_50"):
            if "M2_KD_50" not in models or student not in models:
                continue
            count = []
            for month in payload["supports"]:
                passing = 0
                for seed in seeds:
                    full = index[seed,"M2_KD_50",month]
                    small = index[seed,student,month]
                    passing += full[0]-small[0]<=2 and full[1]>=5*small[1]
                count.append(f"{passing}/{len(seeds)}")
            print(f"  추가 학습 예산까지 맞춘 교사 기준 {student} 개별 통과(4월/5월): "+" · ".join(count))


if __name__ == "__main__":
    main()
