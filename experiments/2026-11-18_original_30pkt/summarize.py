"""Read retained predictions and independently recompute the comparisons for the report."""
from pathlib import Path
import json
import numpy as np

H=Path(__file__).resolve().parent
def load(p): return json.loads(p.read_text())

def metrics(y,p):
    labels,iy=np.unique(y,return_inverse=True)
    n=np.bincount(iy);hits=np.bincount(iy[y==p],minlength=len(n))
    return {"accuracy":float(np.mean(y==p)),"macro_recall":float(np.mean(hits/n))}, hits/n

def compare(names,ys,preds):
    by_method={k:[] for k in names}
    for k in names:
        for i in range(len(preds[k])):
            m,_=metrics(ys,preds[k][i])
            by_method[k].append(m)
    diffs=[]
    for a,b in zip(preds[names[0]],preds[names[1]]):
        diffs.append(metrics(ys,b)[1]-metrics(ys,a)[1])
    delta=np.mean(diffs,axis=0)
    rng=np.random.default_rng(20261146)
    boot=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
    return {"per_run":by_method,
            "means":{k:{i:float(np.mean([r[i] for r in ms])) for i in ms[0]} for k,ms in by_method.items()},
            "delta_macro_recall_interval_resampling_test_domains":np.quantile(boot,[.025,.975]).tolist()}

def main():
    p=load(H/"pilot_results.json")
    z=np.load(H/"pilot_predictions.npz")
    kinds=("author","three_regions")
    values={k:[z[f"{k}_{s}"] for s in (461,462,463)] for k in kinds}
    summary={"pilot":compare(kinds,z["truth"],values)}
    for r in p:
        m,_=metrics(z["truth"],z[f"{r['kind']}_{r['seed']}"])
        assert np.allclose(list(m.values()),[r['test']['accuracy'],r['test']['macro_recall']])
    u=load(H/"ucd_results.json");zuc=np.load(H/"ucd_predictions.npz")
    for r in u["runs"]:
        group=r['test'];pr=zuc[f"{r['model']}_{group}_{r['split']}"]
        assert int(sum(pr==zuc["truth_"+group]))==r['correct']
    assert all(abs(u["mean_accuracy"]["author_gem"][g]-a)<1e-10 for g,a in u["author_published_accuracy"].items())
    summary["ucd_knn"]=u['mean_accuracy']
    ft=sorted((H/"ucd_ft").glob("*.json"))
    if len(ft)==20:
        fr=[load(f) for f in ft]
        result={}
        for k in ("author_avg","avg_three_regions"):
            subset=[r for r in fr if r["kind"]==k]
            assert sorted(r["seed"] for r in subset)==list(range(10))
            for r in subset:
                pred=np.load(H/"ucd_ft"/f"{k}_{r['seed']}.npz")
                for g in ("human","script"):
                    assert np.isclose(np.mean(pred[g]==zuc["truth_"+g]),r["test"][g])
            result[k]={g:float(np.mean([r['test'][g] for r in subset])) for g in ("human","script")}
        summary["ucd_finetune"]=result
    full=H/"colab"
    if all((full/f"{k}_prediction.npz").is_file() for k in (*kinds,"published")):
        truth=None;preds={}
        for k in (*kinds,"published"):
            z=np.load(full/f"{k}_prediction.npz")
            if truth is not None:assert np.array_equal(z["truth"],truth)
            truth=z["truth"];preds[k]=[z["pred"]]
            m,_=metrics(truth,z["pred"])
            recorded=load(full/f"{k}_test_30.json")
            assert np.isclose(recorded["acc"],m["accuracy"]) and np.isclose(recorded["recall"],m["macro_recall"])
        assert len(truth)==1_000_000 and len(np.unique(truth))==500
        summary["full"]=compare(kinds,truth,preds)
        summary["full"]["published_checkpoint"]=metrics(truth,preds["published"][0])[0]
        domain_ids, counts = np.unique(truth, return_counts=True)
        quartiles = np.array_split(np.lexsort((domain_ids, -counts)), 4)
        recalls = {kind: metrics(truth, preds[kind][0])[1] for kind in kinds}
        summary["full"]["quartiles_by_test_frequency"] = [
            {kind: float(recalls[kind][group].mean()) for kind in kinds}
            for group in quartiles
        ]
        correct_a, correct_b = (preds[kind][0] == truth for kind in kinds)
        summary["full"]["changed_answers"] = {
            "only_author_correct": int((correct_a & ~correct_b).sum()),
            "only_team_correct": int((correct_b & ~correct_a).sum()),
        }
        domains=load(H/"pilot_split.json")["classes"]
        literal=np.array(["$" not in d for d in domains])
        mask=literal[truth]
        summary["full"]["literal_only_n_domains"]=int(len(np.unique(truth[mask])))
        summary["full"]["literal_only"]={k:metrics(truth[mask],v[0][mask])[0] for k,v in preds.items()}
        for e in range(30):
            assert load(full/f"author_sample_{e:02}.json")==load(full/f"three_regions_sample_{e:02}.json")
        assert load(full/"split.json")==load(H/"full/split.json")
    (H/"comparisons.json").write_text(json.dumps(summary,indent=2))
    print({k:v.get("means",v) for k,v in summary.items()})
if __name__=="__main__":main()
