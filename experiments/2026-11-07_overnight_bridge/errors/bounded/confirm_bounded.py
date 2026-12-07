"""Absolute and paired, weighted and unweighted results on all prelocked branches."""
import json
import sys
from pathlib import Path
from itertools import product
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from api import FrozenDecision
from assets import CACHE, HERE, MODELS, SEEDS, TEST, archive, dump,setup,sha,table
from cohort import load,score,strict_mask
from confirm import await_path,eval_arrays,service
from models import logq,metric,np
from residual import full,gate_parts,gated
import torch


def key(r):return json.dumps(r,sort_keys=True,separators=(",",":"))


def batch_preds(q,features,ds):
    unique={}
    outputs={}
    for name,dec in ds.items():
        r=dec.spec
        if dec.raw:outputs[name]=q.argmax(1);continue
        family=r["scope"],r["features"]
        if family not in unique:
            h=np.column_stack([logq(q),features]) if dec.needs_packets else logq(q)
            t=torch.from_numpy(h)
            with torch.no_grad():
                y=dec.net(torch.clamp((t-dec.mu)/dec.sd,-12,12)).numpy()
            unique[family]=y
        z=logq(q)+r["alpha"]*unique[family]
        if r["kind"]=="full":
            outputs[name]=full(z,dec.lp,r["g"])
        else:
            outputs[name]=gated(gate_parts(q,z,dec.lp,r["g"],r["tg"],r["outgap"]),r["veto"],r["rescue"])
    return outputs


def run():
    setup()
    lock=json.loads((BASE/"selection.lock.json").read_text())
    for p,d in lock["code"].items():assert sha(HERE/p)==d,p
    for p,d in lock["files"].items():assert sha(BASE/p)==d,p
    compact=HERE.parent/"compact/audit"
    common=json.loads((compact/"ready.json").read_text())
    with np.load(BASE/"ever_seen.npz") as z:rem={k:z[k] for k in z.files}
    dest=BASE/"confirmed";dest.mkdir(exist_ok=True)
    stats,services,checks,audits=[],[],{},{}
    for tag in TEST:
        await_path(CACHE/f"{tag}.json")
        r=load(tag)
        keep,a=strict_mask(r,rem)
        tag2="S_May" if tag=="may_S" else tag
        p=compact/f"{tag2}.npz"
        receipt=common["populations"][tag2]
        assert sha(p)==receipt["mask_sha256"]
        with np.load(p) as z:
            np.testing.assert_array_equal(z["id"],r["id"]);np.testing.assert_array_equal(z["y"],r["y"])
            shared=keep&z["keep_union"]
        audits[tag]={**a,"strict_shared":int(shared.sum()),"common_audit":sha(compact/"ready.json")}
        for model,seed in product(MODELS,SEEDS):
            await_path(CACHE/f"{tag}_{seed}.json")
            print("apply",tag,model,seed,flush=True)
            path=dest/f"{tag}_{model}_{seed}.npz"
            choices=lock["models"][model]
            uniq=list(dict.fromkeys(key(d) for d in choices.values()))
            if path.exists():
                with np.load(path) as z:
                    assert str(z["lock"])==sha(BASE/"selection.lock.json")
                    np.testing.assert_array_equal(r["id"],z["id"])
                    preds={n:z[f"r{i}"] for i,n in enumerate(uniq)}
            else:
                q=score(tag,seed,model,r["id"])
                ds={}
                for name,recipe in choices.items():
                    k=key(recipe)
                    if k not in ds:ds[k]=FrozenDecision(model,seed,"bounded",name)
                preds={n:np.empty(len(q),dtype="u1") for n in uniq}
                for lo in range(0,len(q),4096):
                    sl=slice(lo,min(len(q),lo+4096))
                    for n,out in batch_preds(q[sl],r["features"][sl],ds).items():preds[n][sl]=out
                archive(path,id=r["id"],lock=sha(BASE/"selection.lock.json"),
                        **{f"r{i}":p for i,p in enumerate(preds.values())})
                del q,ds
            checks[path.name]=sha(path)
            for scope,mask in (("all",np.ones_like(keep)),("strict",keep),("strict_shared",shared)):
                pack={}
                for i,n in enumerate(uniq):
                    days,cm,ncm=eval_arrays(r["y"][mask].astype("i8"),preds[n][mask].astype("i8"),r["weight"][mask],r["day"][mask])
                    pack[f"r{i}"]=cm;pack[f"n{i}"]=ncm
                    m=metric(cm.sum(0))
                    for label,recipe in choices.items():
                        if key(recipe)!=n:continue
                        stats.append(dict(month=tag,scope=scope,model=model,seed=seed,recipe=label,setting=n,
                                          n=int(ncm.sum()),weight=float(cm.sum()),**m))
                        services.extend(service(cm.sum(0),ncm.sum(0),label,model,seed,scope,tag))
                archive(dest/f"day_{tag}_{model}_{seed}_{scope}.npz",day=days,settings=np.array(uniq),**pack)
        table(dest/f"{tag}_seed_metrics.csv",[s for s in stats if s["month"]==tag])
    table(BASE/"seed_metrics.csv",stats);table(BASE/"service_metrics.csv",services)
    dump(BASE/"test_audit.json",audits);dump(BASE/"test_receipt.json",{"lock":sha(BASE/"selection.lock.json"),
        "input_source":{t:json.loads((CACHE/f"{t}.json").read_text()) for t in TEST},"predictions":checks})

if __name__=="__main__":run()
