"""Summarize paired errors, application F1, and monthly results of deployed models."""
import csv
import json
import numpy as np
from models import BUNDLE, DATA, EXP, HERE
from full_eval import summarize
from learn import measure


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    labels = json.loads((BUNDLE / "manifest.json").read_text())["classes"]
    root = HERE / "full"
    y = np.load(DATA / "test/y.npy").astype("i8")
    day = np.load(DATA / "test/day.npy")
    month = day.astype("datetime64[D]").astype("datetime64[M]")
    pred = {m: np.load(root / (m + ".npy"), mmap_mode="r") for m in (
        "rerank_accuracy", "interpolation_accuracy", "disagreement_gate_accuracy", "accurate", "compact")}
    if (root/"distilled_scores.json").exists():
        pred["distilled"] = np.load(root/"distilled.npy",mmap_mode="r")
    pred["original"] = np.load(EXP / "2026-11-18_report_followup/remote/fresh_results/always.npy", mmap_mode="r")
    stats = {m: measure(y, p) for m, p in pred.items()}
    support = np.bincount(y, minlength=53)
    class_rows = [dict(app=label, n=int(support[j]), **{m: 100*v["class_f1"][j] for m, v in stats.items()})
                  for j, label in enumerate(labels)]
    out = HERE.parents[1] / "reports/2026-11-19_app_classifier"
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "서비스별_F1.csv", class_rows)
    rows = []
    for mo in np.unique(month):
        mask = month == mo
        for m, p in pred.items():
            a = measure(y[mask], p[mask])
            rows.append(dict(month=str(mo), model=m, n=int(mask.sum()), accuracy=100*a["accuracy"], macro_f1=100*a["macro_f1"],
                             classes_present=int(np.unique(y[mask]).size)))
    write_rows(out / "월별_분류.csv", rows)
    result = {}
    for name in ("interpolation_accuracy", "disagreement_gate_accuracy", "original"):
        diff = summarize(y, day, pred["rerank_accuracy"], pred[name])
        diff.pop("per_class_f1")
        result["rerank_minus_" + name] = diff
    if "distilled" in pred:
        diff=summarize(y,day,pred["distilled"],pred["accurate"])
        diff.pop("per_class_f1")
        result["distilled_minus_accurate"]=diff
    miss = pred["rerank_accuracy"] != y
    cm = np.bincount(y[miss]*53 + pred["rerank_accuracy"][miss], minlength=53**2)
    result["most_frequent_remaining_errors"] = [[labels[i//53], labels[i%53], int(cm[i])] for i in np.argsort(-cm)[:8]]
    w = json.loads((HERE / "week45_results.json").read_text())
    a = EXP / "2026-10-01_autoloop/current_runtime_results/cross_period_quic22/servicemap.csv"
    b = HERE.parents[1] / "research/2026-09-22_plan_support/data/servicemap.csv"
    def domains(path):
        with path.open() as f:
            return {r["Tag"]: {s.strip().lower() for s in r["Domains"].split(",") if s.strip()} for r in csv.DictReader(f)}
    old, new = domains(a), domains(b)
    same = [i for i, tag in enumerate(labels) if old.get(tag) and old.get(tag) == new.get(tag) and "background" not in tag]
    result["unchanged_2022_domain_sets"] = [labels[i] for i in same]
    with np.load(HERE / "week45_predictions.npz") as ar:
        yy = ar["y"]
        keep = np.isin(yy, same)
        result["same_domains_2022"] = {"rows": int(keep.sum()), "classes": len(same), "models": {}}
        for name in w["metrics"]:
            r = measure(yy[keep], ar[name][keep])
            result["same_domains_2022"]["models"][name] = dict(accuracy=r["accuracy"], macro_f1=np.array(r["class_f1"])[same].mean())
    (root / "breakdown.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
