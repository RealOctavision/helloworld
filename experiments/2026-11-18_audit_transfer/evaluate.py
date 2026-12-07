"""Fixed direct-correction policies, specified in protocol.md before scoring."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from bounded import limited_swaps

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-11-18_novelty_probe"
TLS = HERE.parent / "2026-11-18_quic_tls_comparison/tls"
sys.path.insert(0, str(OLD))
from byte_audit import BASE, inclusion


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def month_eval(b, p, y, month, classes):
    b = b.astype("f8")
    assert len(b) >= 500 and np.isfinite(b).all() and (b >= 0).all() and b.sum() > 0
    assert np.all((0 <= p) & (p < len(classes))) and np.all((0 <= y) & (y < len(classes)))
    nclass = len(classes)
    total = b.sum()
    count = lambda labels, weights: np.bincount(labels, weights=weights, minlength=nclass)
    excess = count(p,b) - count(y,b)
    share = lambda diff: float(50*np.abs(diff).sum()/total)
    wrong = p != y
    rng = np.random.default_rng(3681 + month)
    perm = rng.permutation(len(y))
    top_perm = np.random.default_rng(87001 + month).permutation(len(y))
    top_order = top_perm[np.argsort(-b[top_perm],kind="stable")]
    pilot_pi = inclusion(np.maximum(1,b[perm]),100)
    cumulative = np.cumsum(pilot_pi)
    cumulative[-1] = 100
    # Stable ranks exactly reproduce sorting all remaining flows, including ties.
    def select(pilot, tie_order, learned):
        if learned:
            mistakes = wrong[pilot].astype(float)
            overall = (mistakes.sum()+.5)/(len(pilot)+1)
            rates = (count(p[pilot], mistakes)+4*overall)/(np.bincount(p[pilot],minlength=nclass)+4)
            priority = b*rates[p]
        else:
            priority = b
        remaining = tie_order[~np.isin(tie_order,pilot)]
        chosen = remaining[np.argsort(-priority[remaining],kind="stable")[:500-len(pilot)]]
        return np.r_[pilot,chosen]

    def assess(ids):
        assert len(ids)==500 and len(np.unique(ids))==500
        delta=count(p[ids],b[ids])-count(y[ids],b[ids])
        return [share(excess-delta),float(100*b[ids][wrong[ids]].sum()/total),int(wrong[ids].sum())]

    top=assess(top_order[:500])
    results={"top":[top], "anchor100":[assess(select(top_order[:100],top_perm,True))],
             "anchor250":[assess(select(top_order[:250],top_perm,True))], "fixed":[], "pilot_size":[]}
    for off in rng.random(100):
        pilot=perm[np.searchsorted(cumulative,np.arange(100)+off,side="right")]
        results["fixed"].append(assess(select(pilot,perm,True)))
        results["pilot_size"].append(assess(select(pilot,perm,False)))
    receipts={}
    choices=limited_swaps(b,p,top_order,top_perm,y[top_order[:250]],nclass)
    for method,(choice,num_swaps,bound) in choices.items():
        results[method]=[assess(choice)]
        audited=lambda ids: count(y[ids],b[ids])-count(p[ids],b[ids])
        report_distance=share(audited(choice)-audited(top_order[:500]))
        assert abs(results[method][0][0]-top[0])<=report_distance+1e-10
        assert report_distance<=bound+1e-10 and bound<=.25
        receipts[method]=dict(swaps=num_swaps,bound_pp=float(bound),observed_report_distance_pp=report_distance)
    stats={}
    for method, values in results.items():
        errors, corrected, nwrong = np.array(values).T
        stats[method]=dict(error=float(errors.mean()), gain=float(top[0]-errors.mean()),
                           p10_p90=np.quantile(errors,[.1,.9]).tolist(),
                           single_run_win=float((errors<top[0]-1e-12).mean()),
                           single_run_tie=float((abs(errors-top[0])<=1e-12).mean()),
                           wrong_bytes_pct=float(corrected.mean()), wrong_count=float(nwrong.mean()))
    first=np.argsort(-np.abs(excess),kind="stable")[:5]
    return dict(month=month,n=len(y),bytes=int(total),actual_classes=int(len(np.unique(y))),
                accuracy=float((~wrong).mean()),top500_bytes_pct=float(100*b[top_order[:500]].sum()/total),
                all_wrong_bytes_pct=float(100*b[wrong].sum()/total), unreviewed=share(excess),
                largest_signed_errors_pp={classes[i]:float(100*excess[i]/total) for i in first}, methods=stats, bounds=receipts)


def parity():
    month=202503
    folder=BASE/"fresh"
    m=np.load(folder/"month.npy",mmap_mode="r")
    subset=np.flatnonzero(m==month)
    load=lambda path:np.load(path,mmap_mode="r")[subset]
    a=month_eval(load(folder/"bytes.npy"),load(BASE/"fresh_results/always.npy"),load(folder/"y.npy"),month,list(map(str,range(53))))
    old=json.loads((OLD/"budgeted_results.json").read_text())["orig"]["500"]["months"][str(month)]
    old_top=json.loads((OLD/"byte_results.json").read_text())["500"]["months"][str(month)]["top_bytes"]["raw"]["mean"]
    diff={k:abs(a["methods"][k]["error"]-v) for k,v in [("fixed",old["learned_final"]),("pilot_size",old["largest"]),("top",old_top)]}
    assert max(diff.values())<1e-10, diff
    return diff


def main():
    out={"parity":parity(), "cohorts":{}, "excluded":{}, "input_sha256":{}}
    def evaluate(name, b, y, day, p, classes):
        out["cohorts"][name]=[]
        for m in np.unique(day//100):
            take=day//100==m
            if take.sum()<500:
                out["excluded"].setdefault(name,{})[str(m)]=int(take.sum())
                continue
            row=month_eval(b[take],p[take],y[take],int(m),classes)
            row["days"]=np.unique(day[take]).tolist()
            out["cohorts"][name].append(row)
    for dataset, preds in [("ucd",["pred"]),("quic22",["pred","public"])]:
        source=json.loads((HERE/f"{dataset}_source.json").read_text())
        path=HERE/f"{dataset}.npz"
        assert digest(path)==source["output_sha256"]
        out["input_sha256"][path.name]=source["output_sha256"]
        with np.load(path) as z:
            for model in preds:
                evaluate(dataset+"_"+model,z["b"],z["y"],z["day"],z[model],source["classes"])
    with np.load(TLS/"test.npz") as z:
        b,y,day=(z[k] for k in ("b","y","day"))
    classes=json.loads((TLS/"classes.json").read_text())
    out["input_sha256"]["tls/test.npz"]=digest(TLS/"test.npz")
    for seed in [811,812,813]:
        path=TLS/f"joint_{seed}/test_pred.npy"
        p=np.load(path)
        assert p.shape==y.shape
        out["input_sha256"][f"tls/joint_{seed}/test_pred.npy"]=digest(path)
        evaluate(f"tls_{seed}",b,y,day,p,classes)
    out["input_sha256"]["protocol.md"]=digest(HERE/"protocol.md")
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    with (HERE/"monthly.csv").open("w") as file:
        writer=csv.writer(file)
        writer.writerow(["cohort","month","flows","days","method","unaudited_pp","error_pp","gain_vs_top_pp","single_draw_win","corrected_wrong_bytes_pct","corrected_wrong_flows"])
        for cohort,rows in out["cohorts"].items():
            for r in rows:
                for k,v in r["methods"].items():
                    writer.writerow([cohort,r["month"],r["n"],len(r["days"]),k,r["unreviewed"],v["error"],v["gain"],v["single_run_win"],v["wrong_bytes_pct"],v["wrong_count"]])


if __name__=="__main__":
    main()
