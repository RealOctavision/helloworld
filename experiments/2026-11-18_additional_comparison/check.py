"""Compare frozen systems on the remaining dates of the original four test months."""
import csv, hashlib, json, sys
from pathlib import Path
from runpy import run_path
import numpy as np
import tables
import torch
import lightgbm as lgb

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/"2026-11-18_quic_tls_comparison"
ROOT=OUT.parents[1]
sys.path.insert(0,str(OLD))
from benchmark import load, make, inputs, infer, names, tuning, core
from features import packet_features, stats69
prepare=run_path(str(OLD/"prepare.py"))
canonical,fields,key=(prepare[k] for k in ("canonical","FIELDS","packet_key"))

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def design(d,scope):
    packet=packet_features(d["x"],"with_ipt")
    if scope=="packet":return packet
    return np.column_stack([packet,stats69(d["s"],"with_ipt")])
def fit_extra():
    tr=load("quic","train");va=load("quic","val");c=len(names("quic"))
    y=tr["y"];count=np.bincount(y,minlength=c)
    model=lgb.train(dict(objective="multiclass",num_class=c,verbosity=-1,num_threads=4,max_delta_step=3,learning_rate=.12,num_leaves=15,min_data_in_leaf=12,max_bin=63,force_col_wise=True,deterministic=True),
        lgb.Dataset(design(tr,"all"),label=y,weight=len(y)/(c*count[y])),num_boost_round=240)
    x=design(va,"all");options=[];best=-1
    for n in (60,120,240):
        z=model.predict(x,num_iteration=n,raw_score=True,num_threads=4)
        score,alpha,prior=tuning(z,va["y"],c);options.append([n,alpha,float(score)])
        if score>best:
            best=score;selected=dict(step=n,alpha=alpha,prior=prior.tolist())
    model.save_model(str(OUT/"quic_extended.txt"),num_iteration=selected["step"])
    write("quic_extended.json",dict(selected,validation=options))
    print("Tree validation",options,flush=True)
def freeze():
    files=[OUT/"protocol.md",OUT/"quic_extended.txt",OUT/"quic_extended.json"]
    for p,ref in [("quic","v2_warm"),("tls","v1_warm")]:
        folder=OLD/p
        files.extend(folder/s for s in ("fusion.csv","classes.json","split.json","train.npz","val.npz","test.npz"))
        for path in [folder/f"{k}_{s}" for k in ("joint","position","author_ft",ref) for s in (811,812,813)]:
            files.extend([path/"weights.pt",path/"metrics.json"])
        for k in ("lgb_stable_all","lgb_stable_packet"):
            files.extend([folder/k/"weights.txt",folder/k/"metrics.json"])
    def sha(f):
        with f.open("rb") as fd:return hashlib.file_digest(fd,"sha256").hexdigest()
    write("freeze.json",{str(f.relative_to(ROOT)):sha(f) for f in files})
def sample(p):
    with (OLD/p/"split.json").open() as f:old=json.load(f)
    seen=np.unique(np.concatenate([key(load(p,s)["x"]) for s in ("train","val","test")]))
    occupied=set(old["test"]["days"]); months={d[:6] for d in occupied}
    path=(ROOT/"research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5" if p=="quic" else OLD/"public_data/CESNET-TLS-Year22-XS.h5")
    labels=names(p);rng=np.random.default_rng(48219);pieces=[];drawn=outside=overlap=0
    with tables.open_file(path) as h:
        nodes=sorted([n for n in h.root.flows._f_iter_nodes() if n.name[1:7] in months and n.name[1:] not in occupied],key=lambda n:n.name)
        mapping={int(i):n for n,i in nodes[0].get_enum("APP")}
        lookup=np.array([labels.index(mapping[i]) if i in mapping and mapping[i] in labels else -1 for i in range(max(mapping)+1)])
        for node in nodes:
            idx=np.sort(rng.choice(node.nrows,min(1500,node.nrows),replace=False));r=node.read()[idx]
            x=canonical(r["PPI"][:,:3,:]);y=lookup[r["APP"]];known=y>=0
            valid=known&~np.isin(key(x),seen);drawn+=len(r);outside+=int((~known).sum());overlap+=int((known&~valid).sum())
            r=r[valid];x=x[valid];y=y[valid]
            matrix=lambda cols:np.column_stack([r[k] for k in cols]).astype("f4")
            e=matrix(["PPI_LEN","PPI_ROUNDTRIPS","PPI_DURATION","FLOW_ENDREASON_IDLE","FLOW_ENDREASON_ACTIVE","FLOW_ENDREASON_OTHER"])
            flags=matrix(["FLAG_CWR","FLAG_CWR_REV","FLAG_ECE","FLAG_ECE_REV","FLAG_PSH_REV","FLAG_RST","FLAG_RST_REV","FLAG_FIN","FLAG_FIN_REV"]) if p=="tls" else np.zeros((len(r),9),"f4")
            pieces.append(dict(y=y,x=x,s=matrix(fields),extra=e,flags=flags,day=np.full(len(r),int(node.name[1:]))))
    d={k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    assert len(d["y"])+outside+overlap==drawn and not np.isin(key(d["x"]),seen).any()
    assert set(map(str,np.unique(d["day"]))).isdisjoint(set(sum((a["days"] for a in old.values()),[])))
    write(p+"_cohort.json",dict(days=np.unique(d["day"]).tolist(),rows=len(d["y"]),drawn=drawn,excluded_label=outside,excluded_pattern=overlap,support=np.bincount(d["y"],minlength=len(labels)).tolist()))
    return d
def calibrated(z,r):
    assert np.isfinite(z).all()
    return (z+r["alpha"]*np.array(r["prior"],dtype="f8")).argmax(1)
def evaluate(p):
    d=sample(p);ref="v2_warm" if p=="quic" else "v1_warm";folder=OLD/p
    preds={};trees={};labels=names(p)
    for kind in ["packet","all"]+(["extended"] if p=="quic" else []):
        cat=folder/("lgb_stable_"+kind)
        path=OUT/"quic_extended.txt" if kind=="extended" else cat/"weights.txt"
        meta=OUT/"quic_extended.json" if kind=="extended" else cat/"metrics.json"
        z=lgb.Booster(model_file=str(path)).predict(design(d,kind),raw_score=True,num_threads=4).astype("f4")
        preds["tree_"+kind]=calibrated(z,json.loads(meta.read_text()))[None,:]
        if kind=="all":trees[kind]=z
    with (folder/"fusion.csv").open() as f:
        fusion={(r["method"],int(r["seed"])):(float(r["tree_weight"]),float(r["alpha"])) for r in csv.DictReader(f) if r["tree"]=="packet_and_stats"}
    device="mps" if torch.backends.mps.is_available() else "cpu";core.setup(3)
    for kind in ("position","author_ft","joint",ref):
        pp=[];blend=[];inp=inputs(d,kind)
        for seed in (811,812,813):
            directory=folder/f"{kind}_{seed}";r=json.loads((directory/"metrics.json").read_text())
            m=make(kind,len(labels),seed,labels).to(device);m.load_state_dict(torch.load(directory/"weights.pt",map_location="cpu",weights_only=True))
            z=infer(m,kind,inp,device);pp.append(calibrated(z,r))
            if kind in ("joint",ref,"position"):
                w,alpha=fusion[kind,seed]
                blend.append(calibrated((1-w)*z+w*trees["all"],dict(r,alpha=alpha)))
        preds[kind]=np.stack(pp)
        if blend:preds[kind+"_mix"]=np.stack(blend)
    np.savez_compressed(OUT/(p+"_predictions.npz"),y=d["y"],day=d["day"],**{k:v.astype("i2") for k,v in preds.items()})
    print("Completed",p,len(d["y"]),len(np.unique(d["day"])),device,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="freeze":fit_extra();freeze()
    else:
        assert (OUT/"freeze.json").exists()
        evaluate(sys.argv[1])
