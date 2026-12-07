"""Scores the predeclared 85% coverage switch on reserved captures and dates."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from runpy import run_path
import sys
import tarfile

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import tables
from evaluate import HERE, digest, month_eval

EXP = HERE.parent
MODEL = EXP / "2026-11-18_quic_tls_comparison"
EXTRA = EXP / "2026-11-18_additional_comparison"


def score(name, b, y, day, p, classes, origin):
    months=day//100
    rows=[]
    excluded={}
    for m in np.unique(months):
        use=months==m
        if use.sum()<500:
            excluded[str(m)]=int(use.sum())
            continue
        row=month_eval(b[use],p[use],y[use],int(m),classes)
        row["days"]=np.unique(day[use]).tolist()
        row["switch"]="anchor250" if row["top500_bytes_pct"]>=85 else "fixed"
        rows.append(row)
    data=dict(origin=origin, rows=rows, excluded=excluded,
              protocol_sha256=digest(HERE/"holdout_protocol.md"))
    (HERE/f"confirm_{name}.json").write_text(json.dumps(data,indent=2)+"\n")


def cesnet(name, deployed=False):
    directory=MODEL/name
    meta=json.loads((EXTRA/f"{name}_cohort.json").read_text())
    src=(MODEL/"public_data/CESNET-TLS-Year22-XS.h5" if name=="tls" else
         EXP.parent/"research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5")
    prep=run_path(str(MODEL/"prepare.py"))
    keys=prep["packet_key"]
    prior=[]
    for part in ("train","val","test"):
        with np.load(directory/f"{part}.npz") as z:
            prior.append(keys(z["x"]))
    seen=np.unique(np.concatenate(prior))
    rng=np.random.default_rng(48219)
    labels=json.loads((directory/"classes.json").read_text())
    b,y,day,ids=[],[],[],[]
    source_pred=[]
    confidence=[]
    if deployed:
        assert name=="quic"
        import torch
        bundle=EXP/"2026-11-15_weak8_colab/model_bundle"
        sys.path.insert(0,str(bundle))
        from inference_api import Predictor
        from context_model import forward_neural
        from features import stats69
        import xgboost as xgb
        torch.set_num_threads(3)
        fixed=Predictor("whole_flow_with_ipt",version="new")
        assert set(labels)==set(fixed.classes)
    with tables.open_file(src) as h:
        for d in meta["days"]:
            node=h.get_node(f"/flows/D{d}")
            ix=np.sort(rng.choice(node.nrows,min(1500,node.nrows),replace=False))
            r=node.read_coordinates(ix)
            mapping={int(i):k for k,i in node.get_enum("APP")}
            vocab={k:i for i,k in enumerate(labels)}
            truth=np.array([vocab.get(mapping[int(i)],-1) for i in r["APP"]])
            keep=(truth>=0)&~np.isin(keys(prep["canonical"](r["PPI"][:,:3,:])),seen)
            if deployed:
                selected=r[keep]
                raw=np.column_stack([selected[k] for k in prep["FIELDS"]]).astype("f4")
                x=prep["canonical"](selected["PPI"][:,:3,:])
                with torch.inference_mode():
                    neural=np.concatenate([forward_neural(fixed.cnn,torch.as_tensor(x[i:i+1024],dtype=torch.float32),
                                          raw[i:i+1024]).numpy() for i in range(0,len(x),1024)])
                tree=fixed.tree.predict(xgb.DMatrix(stats69(raw,"with_ipt"),nthread=2),output_margin=True)
                weight=fixed.weight
                logits=(1-weight)*neural+weight*tree+fixed.bias[np.searchsorted(fixed.bounds,(x[:,1]!=0).sum(1))]
                source_pred.extend(np.array([labels.index(c) for c in fixed.classes])[logits.argmax(1)])
                confidence.extend(1/np.exp(logits-logits.max(1,keepdims=True)).sum(1))
            y.extend(truth[keep])
            b.extend(r["BYTES"][keep].astype("i8")+r["BYTES_REV"][keep].astype("i8"))
            day.extend([d]*int(keep.sum()))
            ids.extend(r["ID"][keep])
    pred_path=EXTRA/f"{name}_predictions.npz"
    with np.load(pred_path) as z:
        assert np.array_equal(y,z["y"]) and np.array_equal(day,z["day"])
        pred=z["joint"][0]
    assert len(set(ids))==len(ids)==meta["rows"]
    assert set(day).isdisjoint(map(int,json.loads((directory/"split.json").read_text())["test"]["days"]))
    origin=dict(model="joint_811",prediction_sha256=digest(pred_path),source_sha256=digest(src),
                row_id_sha256=hashlib.sha256(np.array(ids,dtype="<i8").tobytes()).hexdigest())
    if deployed:
        paired=json.loads((HERE/"confirm_quic.json").read_text())["origin"]
        assert paired["row_id_sha256"]==origin["row_id_sha256"]
        origin.update(model="whole_flow_with_ipt:new",model_sha256=digest(bundle/"manifest.json"),
                      deployed_prediction_sha256=hashlib.sha256(np.asarray(source_pred,dtype="<i2").tobytes()).hexdigest())
        pred=np.array(source_pred)
        original=HERE/"confirm_quic_deployed.json"
        if original.exists():
            assert origin["deployed_prediction_sha256"]==json.loads(original.read_text())["origin"]["deployed_prediction_sha256"]
        from confidence import score as confidence_score
        confidence_score("quic_deployed",np.array(b),np.array(y),pred,np.array(day),np.array(confidence))
    score(name+("_deployed" if deployed else ""),np.array(b),np.array(y),np.array(day),pred,labels,origin)


def mirage(path):
    days, apps, features, total = [],[],[],[]
    seen=set()
    counts=Counter()
    cache={}
    with tarfile.open(path,"r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".json") or Path(member.name).name.startswith("._"):
                continue
            match=re.fullmatch(r"(\d+)_(.+?)_MIRAGE-2019_.*\.json",Path(member.name).name)
            assert match, member.name
            stamp,app=match.groups()
            date=int(datetime.fromtimestamp(int(stamp),timezone.utc).strftime("%Y%m%d"))
            raw=tar.extractfile(member).read()
            h=hashlib.sha256(raw).hexdigest()
            counts["json_files"]+=1
            if h in seen:
                counts["duplicate_files"]+=1
                continue
            seen.add(h)
            data=json.loads(raw)
            for flow in data.values():
                counts["all_flows"]+=1
                meta=flow["flow_metadata"]
                if meta["BF_label"]!=app:
                    counts["label_mismatch"]+=1
                    continue
                pkt=flow["packet_data"]
                sizes=np.asarray(pkt["L4_payload_bytes"][:30],dtype="i8")
                directions=np.asarray(pkt["packet_dir"][:30],dtype="i8")
                if len(sizes)==0 or len(directions)!=len(sizes) or meta["BF_IP_packet_bytes"]<=0:
                    counts["invalid_or_empty"]+=1
                    continue
                assert np.all((directions==0)|(directions==1)) and np.all(sizes>=0)
                vec=np.zeros(30,dtype="i4")
                vec[:len(sizes)]=sizes*(2*directions-1)
                days.append(date)
                apps.append(cache.setdefault(app,app))
                total.append(meta["BF_IP_packet_bytes"])
                features.append(vec)
    days, total = np.array(days), np.array(total)
    labels,y=np.unique(apps,return_inverse=True)
    x=np.stack(features)
    start=next(m for m in np.unique(days//100) if (days//100<=m).sum()>=500)
    train=days//100<=start
    model=RandomForestClassifier(n_estimators=160,min_samples_leaf=3,class_weight="balanced_subsample",random_state=811,n_jobs=2)
    model.fit(x[train],y[train])
    origin=dict(source_sha256=digest(path),download_bytes=path.stat().st_size,files_and_filter_counts=dict(counts),
                train_last_month=int(start),train_n=int(train.sum()),train_class_count=int(len(np.unique(y[train]))),
                eval_unseen_apps=int((~np.isin(y[~train],np.unique(y[train]))).sum()),
                retained_month_counts={str(m):int((days//100==m).sum()) for m in np.unique(days//100)},
                mirage_protocol_sha256=digest(HERE/"mirage_protocol.md"))
    assert not set(days[train])&set(days[~train])
    probabilities=model.predict_proba(x[~train])
    pred=model.classes_[probabilities.argmax(1)]
    score("mirage",total[~train],y[~train],days[~train],pred,labels.tolist(),origin)
    from confidence import score as confidence_score
    confidence_score("mirage",total[~train],y[~train],pred,days[~train],probabilities.max(1))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",choices=["quic","tls","mirage","quic_deployed"])
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    if args.source=="mirage":
        if args.archive is None or args.archive.stat().st_size!=1457287750:
            parser.error("Pass the complete official v2 tarball (1,457,287,750 bytes)")
        mirage(args.archive)
    else:
        cesnet("quic" if args.source=="quic_deployed" else args.source,args.source=="quic_deployed")
