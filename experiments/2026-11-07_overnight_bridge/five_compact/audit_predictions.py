"""Independently recalculate primary/reference scores (and any archived parent agreement)."""
import csv
from assess_compact import *
from sklearn.metrics import f1_score

def go(pop):
    m.setup()
    r=q.read(HERE/f"{pop}_verification.json")
    if pop=="S_April":
        assert r["global_holdout_lock"]==q.sha(HERE.parent/"review/final_family_lock.json")
    x,y,day,ids,w=historical.s_data(pop);del x
    assert m.rowhash(ids)==r["ids"]
    wc=w.astype("f8");support=np.bincount(y,weights=wc,minlength=20);uniform=wc/support[y]
    with (HERE/f"{pop}_metrics.csv").open() as f:rows=list(csv.DictReader(f))
    out=[]
    for seed in SEEDS:
        p=HERE/f"predictions/{pop}/s{seed}.npz"
        assert r["outputs"][str(seed)]==q.sha(p)
        with np.load(p) as z:
            np.testing.assert_array_equal(ids,z["id"]);np.testing.assert_array_equal(y,z["y"])
            parent=PAIR/f"predictions/{pop}/{KEY}_s{seed}.npz"
            if parent.exists():
                with np.load(parent) as old:
                    np.testing.assert_array_equal(old["id"],ids)
                    for a,b in (("full_CE","adapted_CE"),("full_KD","adapted_KD"),("teacher","dual_teacher")):
                        np.testing.assert_array_equal(old[b],z[a])
            for arm in BFORM:
                pred=z[arm];assert np.all((0<=pred)&(pred<20))
                rec=next(v for v in rows if int(v["seed"])==seed and v["subset"]=="all" and v["arm"]==arm)
                d1=abs(float(rec["natural"])-f1_score(y,pred,average="macro",sample_weight=wc))
                d2=abs(float(rec["uniform"])-f1_score(y,pred,average="macro",sample_weight=uniform))
                assert max(d1,d2)<1e-10,(seed,arm,d1,d2)
                out.append(dict(seed=seed,arm=arm,natural_difference=d1,uniform_difference=d2,
                                parent_readout_checked=parent.exists()))
    q.dump(HERE/f"{pop}_library_validation.json",{"implementation":"sklearn.metrics.f1_score","checks":out,
        "max_natural_error":max(x["natural_difference"] for x in out),"max_uniform_error":max(x["uniform_difference"] for x in out)})
if __name__=="__main__":go(sys.argv[1])
