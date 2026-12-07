"""Independent readout for the locked 206–210 matched teacher/student pairs."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NEW=HERE.parent
FAC=NEW.parent
EXP=FAC.parent
for path in (FAC, EXP/"evaluation", EXP/"review"):
    sys.path.insert(0,str(path))
from factor_model import load_compact
from readout import C, CLASSES, MONTHS, PREP, SCHOOL, TEACHER_FITS, arr_sha, file_sha, full_meta, get_prediction, write_json
from summarize import NAMES, scores, write_csv
from audit_expanded_exposure import canonical_rows, refs
sys.path.insert(0,str(SCHOOL))
from models import make_model

SEEDS=tuple(range(206,211))
ARMS=("M2","D_KD")
TAGS=(*MONTHS,"S_May")
S_FOLDER=EXP/"review/replication"
PRED=HERE/"predictions"


def weight_path(arm,seed):
    if arm=="M2": return NEW/"teachers"/f"s{seed}"/"best.pt"
    return NEW/"students"/f"s{seed}"/"D_KD.pt"


def all_locked():
    lock=json.loads((NEW/"lock.json").read_text())
    artifacts=lock["artifacts"]
    for seed in SEEDS:
        paths=[weight_path(a,seed) for a in ARMS] + [NEW/"inputs"/f"s{seed}.npz"]
        for path in paths:
            assert file_sha(path)==artifacts[str(path.relative_to(NEW))]
    return artifacts


def dataset(tag):
    if tag in MONTHS:
        meta=full_meta(tag)
        path=PREP / f"evaluation_{tag}.npz"
        with np.load(path) as f: x=f["X"]
        return x,meta,path
    if tag=="S_May":
        man=json.loads((S_FOLDER/"manifest.json").read_text())
        path=S_FOLDER/"S_May.npz"
        assert man["classes"]==CLASSES and file_sha(path)==man["data_hashes"][tag]
    elif tag=="bridge_feb":
        path=PREP/"validation.npz"
        assert file_sha(path)==json.loads((PREP.parent/"manifest.json").read_text())["artifacts"][f"google_included20/{path.name}"]
    else:
        raise ValueError(tag)
    with np.load(path) as f:
        x=f["X"]
        meta={k:f[k] for k in ("id","y","day","weight") if k in f.files}
    return x,meta,path


def m2_model(path,seed):
    m=make_model("M2",C,seed,json.loads((SCHOOL/"config.json").read_text()),load_pretrained=False)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
    return m.eval()


@torch.inference_mode()
def forward(m,x):
    pred=np.empty(len(x),dtype="u1")
    for i in range(0,len(x),96):
        z=m(torch.from_numpy(x[i:i+96]).float())
        assert z.shape[1]==20 and torch.isfinite(z).all()
        pred[i:i+len(z)]=z.argmax(1).numpy()
    return pred


def prepare():
    artifacts=all_locked()
    source_groups={f"train_s{s}": NEW/"inputs"/f"s{s}.npz" for s in SEEDS}
    source_groups["val_feb"]=PREP/"validation.npz"
    groups={}
    for key,path in source_groups.items():
        with np.load(path) as f:
            assert len(f["y"])==4000 and np.all(np.bincount(f["y"],minlength=20)==200)
            assert len(np.unique(f["id"]))==4000
            groups[key]=(set(map(int,f["id"])),set(canonical_rows(f["X"])))
    fit_ids=set().union(*(groups[k][0] for k in source_groups if k.startswith("train")))
    fit_ppi=set().union(*(groups[k][1] for k in source_groups if k.startswith("train")))
    all_ids=fit_ids | groups["val_feb"][0]
    all_ppi=fit_ppi | groups["val_feb"][1]
    groups.update(train_union=(fit_ids,fit_ppi),fit_val_union=(all_ids,all_ppi))
    pops,counts={},[]
    for tag in TAGS:
        x,meta,source=dataset(tag)
        ids,y=meta["id"],meta["y"]
        weight=meta.get("weight",np.ones(len(y)))
        masks={key:np.empty(len(x),dtype=bool) for key in groups}
        id_hits={key:np.isin(ids,np.fromiter(v[0],dtype=np.int64)) for key,v in groups.items()}
        for start in range(0,len(x),2048):
            keys=list(canonical_rows(x[start:start+2048]))
            for k,(_,known) in groups.items():
                masks[k][start:start+len(keys)]=np.fromiter((key in known for key in keys),dtype=bool)
        for name in groups:
            id_hit,ppi_hit=id_hits[name],masks[name]
            hit=id_hit | ppi_hit
            counts.append(dict(source=tag,against=name,n=len(x),exact_id=int(id_hit.sum()),
                exact_ppi=int(ppi_hit.sum()),either=int(hit.sum()),weighted_removed=float(weight[hit].sum()),
                weighted_total=float(weight.sum()),classes_with_hit=int(np.unique(y[hit]).size)))
        clean=~(id_hits["fit_val_union"] | masks["fit_val_union"])
        assert np.unique(y[clean]).size==C and np.unique(ids).size==len(ids)
        path=HERE/f"clean_{tag}.npy"
        np.save(path,clean,allow_pickle=False)
        pops[tag]=dict(path=str(source),file_sha256=file_sha(source),id_sha256=arr_sha(ids),y_sha256=arr_sha(y),
            mask_sha256=file_sha(path),n=len(y),n_clean=int(clean.sum()),n_dates=int(np.unique(meta["day"]).size),
            weighted_n=float(weight.sum()),weighted_n_clean=float(weight[clean].sum()))
    write_csv(HERE/"overlap.csv",counts)
    write_json(HERE/"populations.json",dict(source_artifacts=artifacts,lock_sha256=file_sha(NEW/"lock.json"),
        inputs={k:dict(path=str(v),sha256=file_sha(v)) for k,v in source_groups.items()},
        n_unique_fit_ids=len(fit_ids),n_unique_fit_ppi=len(fit_ppi),n_unique_fit_val_ids=len(all_ids),
        n_unique_fit_val_ppi=len(all_ppi),sources=pops))


def infer(seed):
    artifacts=all_locked()
    PRED.mkdir(exist_ok=True)
    models={}
    for arm in ARMS:
        cp=weight_path(arm,seed)
        m=m2_model(cp,seed) if arm=="M2" else load_compact(cp)
        models[arm]=(m,artifacts[str(cp.relative_to(NEW))])
    for tag in TAGS:
        x,meta,source=dataset(tag)
        source_sha=file_sha(source)
        for arm,(m,sha) in models.items():
            name=f"{arm}_s{seed}_{tag}"
            path=PRED/f"{name}.npy"
            record=PRED/f"{name}.json"
            if record.exists():
                rec=json.loads(record.read_text())
                assert rec["pred_sha256"]==file_sha(path) and rec["checkpoint_sha256"]==sha
                assert rec["input_sha256"]==source_sha and rec["id_sha256"]==arr_sha(meta["id"])
                continue
            start=time.monotonic()
            pred=forward(m,x)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f: np.save(f,pred,allow_pickle=False)
            tmp.replace(path)
            write_json(record,dict(checkpoint_sha256=sha,pred_sha256=file_sha(path),input_sha256=source_sha,
                id_sha256=arr_sha(meta["id"]),y_sha256=arr_sha(meta["y"]),rows=len(x),arm=arm,seed=seed,
                lock_sha256=file_sha(NEW/"lock.json"),seconds=time.monotonic()-start,
                params=sum(p.numel() for p in m.parameters())))
            print("completed",name,len(pred),flush=True)


def summarize():
    artifacts=all_locked()
    pops=json.loads((HERE/"populations.json").read_text())
    assert pops["lock_sha256"]==file_sha(NEW/"lock.json")
    raw_rows,overview,kpis,effects=[],[],[],[]
    for tag in TAGS:
        x,meta,source=dataset(tag)
        del x
        y=meta["y"].astype(np.int32)
        days,di=np.unique(meta["day"],return_inverse=True)
        n=len(days)
        weights=meta.get("weight",np.ones(len(y)))
        pm=pops["sources"][tag]
        assert file_sha(source)==pm["file_sha256"]
        maskfile=HERE/f"clean_{tag}.npy"
        assert file_sha(maskfile)==pm["mask_sha256"]
        masks={"full":np.ones(len(y),bool),"fit_val_clean":np.load(maskfile)}
        rng=np.random.default_rng(20261107+(int(tag) if tag in MONTHS else 505))
        dmult=rng.multinomial(n,np.full(n,1/n),2000)
        smult=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),2000).T/len(SEEDS)
        predictions={}
        counts={}
        for seed in SEEDS:
            for arm in ARMS:
                key=f"{arm}_s{seed}_{tag}"
                record=json.loads((PRED/f"{key}.json").read_text())
                path=PRED/f"{key}.npy"
                cp=artifacts[str(weight_path(arm,seed).relative_to(NEW))]
                assert record["checkpoint_sha256"]==cp and record["pred_sha256"]==file_sha(path)
                assert record["input_sha256"]==pm["file_sha256"] and record["id_sha256"]==arr_sha(meta["id"])
                assert record["y_sha256"]==arr_sha(meta["y"]) and record["lock_sha256"]==pops["lock_sha256"]
                predictions[arm,seed]=np.load(path)
                assert predictions[arm,seed].shape==y.shape and predictions[arm,seed].max()<C
                counts[arm,seed]=record["params"]
        for split,keep in masks.items():
            point,sim={},{}
            for key,pred in predictions.items():
                arm,seed=key
                cm=np.bincount(di[keep]*C*C + y[keep]*C + pred[keep],weights=weights[keep],
                    minlength=n*C*C).reshape(n,C,C)
                assert (cm.sum((0,2))>0).all()
                point[key]=scores(cm.sum(0))*100
                sim[key]=scores((dmult@cm.reshape(n,-1)).reshape(-1,C,C))*100
                raw_rows.append(dict(source=tag,split=split,seed=seed,arm=arm,n=int(keep.sum()),
                    weighted_n=float(weights[keep].sum()),params=counts[key],**dict(zip(NAMES,point[key]))))
            per=np.stack([point["M2",s]-point["D_KD",s] for s in SEEDS])
            bt=np.stack([sim["M2",s]-sim["D_KD",s] for s in SEEDS])
            dates_ci=np.quantile(bt.mean(0),[.025,.975],axis=0)
            cross_ci=np.quantile((bt*smult[:,:,None]).sum(0),[.025,.975],axis=0)
            passes=[]
            for i,s in enumerate(SEEDS):
                ratio=counts["M2",s]/counts["D_KD",s]
                passed=per[i,0]<=2 and ratio>=5
                passes.append(passed)
                kpis.append(dict(source=tag,split=split,seed=s,M2=point["M2",s][0],D_KD=point["D_KD",s][0],
                    M2_minus_DKD_pp=per[i,0],student_params=counts["D_KD",s],param_ratio=ratio,meets_both=passed))
            for j,metric in enumerate(NAMES):
                effects.append(dict(source=tag,split=split,metric=metric,M2_minus_DKD_pp=per[:,j].mean(),
                    min_seed_pp=per[:,j].min(),max_seed_pp=per[:,j].max(),n_seeds_DKD_ahead=int((per[:,j]<0).sum()),
                    date_low=dates_ci[0,j],date_high=dates_ci[1,j],seed_date_low=cross_ci[0,j],seed_date_high=cross_ci[1,j]))
            for arm in ARMS:
                means=np.stack([point[arm,s] for s in SEEDS]).mean(0)
                overview.append(dict(source=tag,split=split,arm=arm,n=int(keep.sum()),weighted_n=float(weights[keep].sum()),
                    n_seeds=5,**dict(zip(NAMES,means)),KPI_seeds=int(sum(passes)) if arm=="D_KD" else ""))
    for file,rows in (("per_seed",raw_rows),("summary",overview),("kpi",kpis),("effects",effects)):
        write_csv(HERE/(file+".csv"),rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    g=cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare",action="store_true");g.add_argument("--seed",type=int,choices=SEEDS)
    g.add_argument("--summarize",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    if args.prepare: prepare()
    elif args.seed: infer(args.seed)
    else: summarize()
