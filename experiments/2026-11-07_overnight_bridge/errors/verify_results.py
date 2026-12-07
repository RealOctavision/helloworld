"""Recompute locked raw/primary counts from row predictions using sklearn."""
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,f1_score
from assets import HERE,MODELS,TEST,SEEDS,CLASSES,CACHE,setup,dump,sha
from cohort import load
def run():
    setup()
    checks=[]
    for root,phase in ((HERE,"primary"),(HERE/"bounded","bounded")):
        lock=json.loads((root/"selection.lock.json").read_text())
        with (root/"seed_metrics.csv").open() as f:rows=list(csv.DictReader(f))
        with (root/"service_metrics.csv").open() as f:services=list(csv.DictReader(f))
        assert all(len(set(r["service"] for r in services if r["month"]==tag))==20 for tag in TEST)
        for tag in TEST:
            d=load(tag)
            for m in MODELS:
                recipes=lock['models'][m]['recipes'] if phase=="primary" else {k:json.dumps(v,sort_keys=True,separators=(",",":")) for k,v in lock["models"][m].items()}
                uniq=list(dict.fromkeys(recipes.values()))
                for s in SEEDS:
                    p=root/f"confirmed/{tag}_{m}_{s}.npz"
                    with np.load(p) as z:
                        np.testing.assert_array_equal(d["id"],z["id"])
                        for label in ("raw","macro","protected"):
                            pred=z[f"r{uniq.index(recipes[label])}"]
                            record=next(r for r in rows if (r["month"],r["scope"],r["model"],int(r["seed"]),r["recipe"])==(tag,"all",m,s,label))
                            cm=confusion_matrix(d["y"],pred,labels=np.arange(20),sample_weight=d["weight"])
                            natural=f1_score(d["y"],pred,average="macro",sample_weight=d["weight"])
                            weights=d["weight"]/cm.sum(1)[d["y"]]
                            uniform=f1_score(d["y"],pred,average="macro",sample_weight=weights)
                            err=max(abs(float(record['f1'])-natural),abs(float(record['balanced'])-uniform))
                            assert err<1e-10,(tag,m,s,err)
                            checks.append((phase,tag,m,s,label,float(err)))
    result={"independent_library":"sklearn f1_score, confusion_matrix","weighted_full_checks":len(checks),
            "max_error":max(v[-1] for v in checks),"checks":checks,
            "locks":{str(x.relative_to(HERE)):sha(x) for x in (HERE/"selection.lock.json",HERE/"bounded/selection.lock.json")}}
    dump(HERE/"verification.json",result)
if __name__=="__main__":run()
