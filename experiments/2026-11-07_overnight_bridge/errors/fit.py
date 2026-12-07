"""Select on March only, archive all trials and outcomes before confirmation."""
import hashlib
import json
from datetime import datetime, timezone
from itertools import product
import joblib
from assets import CACHE, CLASSES, DEV, HERE, MODELS, SEEDS, TARGETS, dump, setup, sha, table
from cohort import prep_dev, score
from models import (ARMS, BUFFERS, MIXES, binary_scores, confusion, fit_binary, general,
                    general_names, make_general, metric, np, target_rule, threshold_setup)


def best(trials, baseline, names, criterion):
    valid = []
    for name in names:
        ds = [{k: trials[seed][name][k] - baseline[seed][k] for k in baseline[seed]} for seed in SEEDS]
        if min(d["f1"] for d in ds) < -1e-10 or max(d["f1"] for d in ds) <= 1e-10:
            continue
        if criterion == "dual" and min(d["balanced"] for d in ds) < -1e-10:
            continue
        if criterion in ("protected","fpreduced"):
            if min(d[f"{met}{k}"] for d in ds for k in TARGETS for met in ("p","r")) < -1e-10:
                continue
            if not any(all(d[f"p{k}"]>1e-10 for d in ds) for k in TARGETS):
                continue
        if criterion == "fpreduced" and max(d[f"fp{k}"] for d in ds for k in TARGETS) >= 0:
            continue
        gains = [d["f1"] for d in ds]
        valid.append((min(gains),sum(gains)/len(gains),-len(valid),name))
    return max(valid)[-1] if valid else "raw"


def rule_pred(q, x, bundle, name, caches=None):
    if caches is None:
        caches = {}
    cfg = bundle["rules"].get(name)
    base = cfg["base"] if cfg else name
    if base not in caches:
        caches[base] = general(q, bundle["general"], base)
    util = caches[base]
    if not cfg:
        return util.argmax(1)
    if "binary" not in caches:
        caches["binary"] = binary_scores(q,x,bundle["bins"])
    return target_rule(util, caches["binary"][cfg["arm"]], q, cfg["alpha"], cfg["fixed"], cfg["union"])


def run():
    if (HERE/"selection.lock.json").exists():
        raise RuntimeError("selection already locked")
    setup()
    codefiles = ["PROTOCOL.md","assets.py","models.py","cohort.py","fit.py"]
    digest = {p:sha(HERE/p) for p in codefiles}
    receipt = HERE/"fit_design.json"
    if receipt.exists():
        assert json.loads(receipt.read_text())["sha256"] == digest
    else:
        dump(receipt,{"time":datetime.now(timezone.utc).isoformat(),"sha256":digest})
    data, chunks, split = prep_dev()
    train,guard,select = [split[k] for k in ("fit","threshold","select")]
    x,y,month,ids = [data[k] for k in ("features","y","month","id")]
    lock = {"code":digest,"created":None,"models":{},"files":{}}
    audits, catalog = [], []
    for model in MODELS:
        bundles,trials,views,bc = {},{s:{} for s in SEEDS},{},{}
        for seed in SEEDS:
            print("fit",model,seed,flush=True)
            q = np.concatenate([score(tag,seed,model,c["id"]) for tag,c in zip(DEV,chunks)])
            calibrated = make_general(q[train],y[train],month[train])
            bins, sample_audits = fit_binary(q[train],x[train],y[train],month[train],ids[train])
            for row in sample_audits:
                audits.append({"model":model,"seed":seed,**row})
            bundle = {"general":calibrated,"bins":bins,"rules":{}}
            bundles[seed] = bundle
            views[seed] = {name:q[s] for name,s in [("guard",guard),("select",select)]}
            bc[seed] = {name:binary_scores(q[s],x[s],bins) for name,s in [("guard",guard),("select",select)]}
            for name in general_names():
                trials[seed][name] = metric(confusion(y[select], general(q[select],calibrated,name).argmax(1)))
        baseline = {s:trials[s]["raw"] for s in SEEDS}
        bg = best(trials,baseline,general_names(),"macro")
        bp = best(trials,baseline,[n for n in general_names() if n.startswith("prior/")],"macro")
        for seed in SEEDS:
            print("target score",model,seed,flush=True)
            bundle, qg, qs = bundles[seed], views[seed]["guard"], views[seed]["select"]
            for base in dict.fromkeys(["raw",bg]):
                ug = general(qg,bundle["general"],base)
                us = general(qs,bundle["general"],base)
                for arm,alpha,buffer in product(ARMS,MIXES,BUFFERS):
                    g = threshold_setup(ug,bc[seed]["guard"][arm],qg,y[guard],alpha,buffer)
                    for union in (False,True):
                        name = f"target|{arm}|{base}|{alpha:g}|{buffer:g}|{int(union)}"
                        bundle["rules"][name] = {"base":base,"arm":arm,"alpha":alpha,
                                                 "buffer":buffer,"union":union,"fixed":g}
                        pred = target_rule(us,bc[seed]["select"][arm],qs,alpha,g,union)
                        trials[seed][name] = metric(confusion(y[select],pred))
            path = HERE/f"{model}_{seed}.joblib"
            joblib.dump(bundle,path,compress=3)
            lock["files"][path.name] = sha(path)
        names = list(trials[SEEDS[0]])
        chosen = {"raw":"raw","prior":bp,"general":bg}
        for criterion in ("macro","dual","protected","fpreduced"):
            chosen[criterion] = best(trials, baseline,names,criterion)
        for arm in ARMS:
            chosen[arm] = best(trials,baseline,[n for n in names if n.startswith(f"target|{arm}|")],"macro")
        for key in ("hard","macro","protected"):
            candidate = chosen[key]
            if candidate.startswith("target|"):
                other = "hard" if "|random|" in candidate else "random"
                chosen[key+"_matched"] = candidate.replace("|random|" if other=="hard" else "|hard|","|"+other+"|",1)
        lock["models"][model] = {"recipes":chosen,"select":{str(s):{k:trials[s][n] for k,n in chosen.items()} for s in SEEDS}}
        for s in SEEDS:
            for n,m in trials[s].items():
                catalog.append({"model":model,"seed":s,"name":n,**m})
    table(HERE/"march_all_candidates.csv", catalog)
    table(HERE/"negative_sampling.csv",audits)
    for p in [HERE/"march_all_candidates.csv", HERE/"negative_sampling.csv",HERE/"dev_splits.json",
              CACHE/"dev_splits.npz",CACHE/"ever_seen.npz",CACHE/"base_fit.npz",
              *[CACHE/f"{tag}_{seed}.npz" for tag in DEV for seed in SEEDS]]:
        lock["files"][str(p.relative_to(HERE))] = sha(p)
    lock["created"] = datetime.now(timezone.utc).isoformat()
    dump(HERE/"selection.lock.json",lock)
    print("LOCK",sha(HERE/"selection.lock.json"),{m:r["recipes"] for m,r in lock["models"].items()},flush=True)


if __name__=="__main__":
    run()
