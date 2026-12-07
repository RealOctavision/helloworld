"""Apply frozen settings only. Write raw predictions, weighted/full and strict results."""
import csv
import time
from pathlib import Path
import joblib
from assets import (CACHE, CLASSES, HERE, MODELS, SEEDS, TEST, archive,
                    dump, setup, sha, table)
from cohort import load, score, strict_mask
from fit import rule_pred
from models import N, TARGETS, confusion, metric, np


def await_path(path):
    deadline=time.monotonic()+60*100
    while not path.exists():
        if time.monotonic()>deadline:raise TimeoutError(path)
        time.sleep(8)


def eval_arrays(y,p,w,day):
    days,inv = np.unique(day,return_inverse=True)
    cells = (inv*N + y)*N + p
    daily = np.bincount(cells, weights=w,minlength=len(days)*N*N).reshape(-1,N,N)
    counts = np.bincount(cells, minlength=len(days)*N*N).reshape(-1,N,N)
    return days, daily, counts


def service(cm, counts, name, model, seed, scope, tag):
    metrics = []
    for i,c in enumerate(CLASSES):
        t,f,p = cm[i,i],cm[i].sum(),cm[:,i].sum()
        nt,nf,npred = counts[i,i],counts[i].sum(),counts[:,i].sum()
        metrics.append(dict(month=tag,scope=scope,model=model,seed=seed,recipe=name,
                            service=c,raw_support=int(nf),raw_tp=int(nt),raw_fp=int(npred-nt),
                            raw_fn=int(nf-nt),support=f,tp=t,fp=p-t,fn=f-t,
                            precision=t/max(p,1e-10),recall=t/max(f,1e-10),
                            f1=2*t/max(f+p,1e-10),frequency=f/cm.sum()))
    return metrics


def main():
    import json
    setup()
    lock = json.loads((HERE/"selection.lock.json").read_text())
    for filename, digest in (lock["code"]|lock["files"]).items():
        assert sha(HERE/filename)==digest, filename
    prec = HERE/"confirmed"
    prec.mkdir(exist_ok=True)
    stats,service_stats,audit,checks = [],[],{},{}
    with np.load(CACHE/"ever_seen.npz") as z:
        refs = {k:z[k] for k in z.files}
    s_rows = load("may_S")
    held = {k:s_rows[k] for k in ("id","key")}
    del s_rows
    for tag in TEST:
        await_path(CACHE/f"{tag}.json")
        rows = load(tag)
        keep,details = strict_mask(rows,refs)
        if tag!="may_S":
            for key in held:
                details[f"overlap_with_S_{key}"] = int(np.isin(rows[key],held[key]).sum())
        audit[tag] = details
        for model in MODELS:
            for seed in SEEDS:
                await_path(CACHE/f"{tag}_{seed}.json")
                print("test",tag,model,seed,flush=True)
                path = prec/f"{tag}_{model}_{seed}.npz"
                recipes = lock["models"][model]["recipes"]
                unique = list(dict.fromkeys(recipes.values()))
                if path.exists():
                    with np.load(path) as z:
                        np.testing.assert_array_equal(rows["id"],z["id"])
                        assert str(z["selection_lock_sha"])==sha(HERE/"selection.lock.json")
                        preds = {n:z[f"r{i}"] for i,n in enumerate(unique)}
                else:
                    bundle = joblib.load(HERE/f"{model}_{seed}.joblib")
                    q = score(tag,seed,model,rows["id"])
                    preds = {n:np.empty(len(q),dtype="u1") for n in unique}
                    for a in range(0,len(q),8192):
                        sl = slice(a,min(a+8192,len(q)))
                        cache = {}
                        for n in unique:
                            preds[n][sl] = rule_pred(q[sl],rows["features"][sl],bundle,n,cache)
                    archive(path,id=rows["id"],selection_lock_sha=sha(HERE/"selection.lock.json"),
                            **{f"r{i}":p for i,p in enumerate(preds.values())})
                    del q
                checks[path.name] = sha(path)
                for kind,mask in (("all",np.ones_like(keep)),("strict",keep)):
                    daily_pack = {}
                    for i,n in enumerate(unique):
                        days,cm,ncm = eval_arrays(rows["y"][mask].astype("i8"),preds[n][mask].astype("i8"),
                                                  rows["weight"][mask],rows["day"][mask])
                        daily_pack[f"r{i}"] = cm
                        daily_pack[f"n{i}"] = ncm
                        combined = cm.sum(0)
                        m = metric(combined)
                        for label,recipe in recipes.items():
                            if recipe != n:continue
                            stats.append(dict(month=tag,scope=kind,model=model,seed=seed,recipe=label,
                                              setting=n,n=int(ncm.sum()),weight=float(cm.sum()),**m))
                            service_stats.extend(service(combined,ncm.sum(0),label,model,seed,kind,tag))
                    archive(prec/f"day_{tag}_{model}_{seed}_{kind}.npz",day=days,
                            settings=np.array(unique), **daily_pack)
        table(HERE/f"confirmed/{tag}_seed_metrics.csv",[s for s in stats if s["month"]==tag])
    table(HERE/"seed_metrics.csv",stats)
    table(HERE/"service_metrics.csv",service_stats)
    dump(HERE/"test_audit.json",audit)
    dump(HERE/"test_receipt.json",{"selection_sha":sha(HERE/"selection.lock.json"),"predictions":checks,
                                   "confirm_sha":sha(Path(__file__))})


if __name__=="__main__":
    main()
