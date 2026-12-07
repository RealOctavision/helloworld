"""Retrospective ranking and Hangouts error-source summaries for the existing contrasts."""
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OLD = {"original", "direct", "rank_kd", "full_kd", "rank_ce"}
RULES = ("raw", "strict", "relaxed")


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def ranks(scores):
    # Frozen set of originally reported students; do not use newly trained arms for their ranking.
    rows = []
    for pop in dict.fromkeys(r["population"] for r in scores):
        for seed in ("501", "502", "mean2"):
            for metric in ("natural", "uniform"):
                def score(rule,arm):
                    vals = [float(r[metric]) for r in scores if r["population"] == pop and r["rule"] == rule and r["model"] == arm and (seed == "mean2" or seed == r["seed"])]
                    assert len(vals) == (2 if seed == "mean2" else 1)
                    return mean(vals)
                raw = {a:score("raw",a) for a in OLD}
                for rule in RULES:
                    cur = {a:score(rule,a) for a in OLD}
                    ordered = sorted(OLD,key=lambda a:(-cur[a],a))
                    reversals = [" vs ".join((a,b)) for a,b in itertools.combinations(sorted(OLD), 2) if (raw[a]-raw[b])*(cur[a]-cur[b])<0]
                    rows.append(dict(population=pop,seed=seed,metric=metric,rule=rule,
                                     ranking=" > ".join(ordered),scores_percent=json.dumps([round(100*cur[a],5) for a in ordered]),
                                     number_reversed_pairs=len(reversals),reversed_from_raw=" | ".join(reversals)))
    write("existing_ranking.csv",rows)


def confusion_sources(scores,services):
    # Omit Hangouts itself because the question asks where false positives originate.
    rows=[]
    for r in scores:
        if r["rule"]!="raw":continue
        key=(r["population"],r["seed"],r["model"])
        ss=[s for s in services if (s["population"],s["seed"],s["model"])==key and s["rule"]=="raw" and s["service"]!="google-hangouts"]
        assert len(ss)==52
        total=float(r["hang_fp_mass"]); mass=float(r["weight_mass"])
        combined=sum(float(s["predicted_hangouts_from_this_true_class_weight"]) for s in ss)
        assert abs(combined-total) < 1e-5
        for s in ss:
            n=int(s["predicted_hangouts_from_this_true_class_count"])
            fp=float(s["predicted_hangouts_from_this_true_class_weight"])
            rows.append(dict(population=key[0],seed=key[1],model=key[2],true_class=s["service"],
                             fp_observed=n,fp_weight=fp,fp_per_100k_flows=1e5*fp/mass,
                             share_of_all_hangouts_false_alarms=fp/total if total else 0))
    write("hangouts_fp_sources.csv",rows)


if __name__=="__main__":
    scores=read("scores.csv")
    ranks(scores)
    confusion_sources(scores,read("services.csv"))
