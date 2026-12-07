"""Compare deployment API to stored per-flow outputs on all populations and both seeds."""
from serve_h53 import FrozenHangoutsRule
from expert import *
from sklearn.metrics import f1_score
import csv

def main():
    p.core.setup(1);lk=p.core.read(HERE/"selection.lock.json")
    rows=list(csv.DictReader((HERE/"metrics.csv").open()))
    checks=[]
    for pop in POPS:
        d=load(HERE/f"data/{pop}.npz")
        for s in SEEDS:
            qd=load(HERE/f"data/{pop}_{s}.npz")
            for model in MODELS:
                q=qd[model];base,r,margin=basics(q)
                # All changed-eligible routes and a fixed spread of ordinary rows exercise both code paths.
                ix=np.unique(np.r_[np.flatnonzero(margin>=-2.4),np.arange(0,len(q),197)])
                for ctx,strict in (("frequency_strict",True),("raw_argmax",False)):
                    saved=load(HERE/f"confirmed/{pop}_{model}_{s}_{ctx}.npz");names=list(saved["rules"])
                    for role in ("guard","strict","suffix_fixed","retrieval_fixed"):
                        alg=FrozenHangoutsRule(model,s,role,strict);pred=alg.from_scores(q[ix],d["X"][ix]);truep=saved[f"p{names.index(spec_key(lk['models'][model][role]))}"]
                        np.testing.assert_array_equal(pred,truep[ix])
                        rr=next(r for r in rows if (r["model"],r["population"],r["context"],int(r["seed"]),r["policy"])==(model,pop,ctx,s,role))
                        other=f1_score(d["y"],truep,average="macro",sample_weight=d["weight"])
                        assert abs(other-float(rr["f1"]))<1e-10
                        checks.append(dict(population=pop,seed=s,model=model,context=ctx,role=role,checked=len(ix),eligible=int((margin>=-2.4).sum()),
                                           n=len(q),argmax_difference=0,weighted_f1_abs_error=abs(other-float(rr["f1"]))))
    table(HERE/"deployment_checks.csv",checks)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
