"""Chronological, disjoint packet-pattern splits for the two official XS corpora."""
from pathlib import Path
import argparse, json, sys
import numpy as np
import tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent / "2026-11-18_report_followup/remote"))
from runpy import run_path
original = run_path(str(HERE.parent / "2026-11-18_report_followup/remote/prepare.py"))
canonical, FIELDS = original["canonical"], original["FIELDS"]

def packet_key(x):
    return np.ascontiguousarray(x[:,1]*x[:,2], dtype="<i2").view("V60").ravel()

def collect(protocol):
    path = (ROOT / "research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5" if protocol=="quic"
            else HERE / "public_data/CESNET-TLS-Year22-XS.h5")
    out = HERE / protocol
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(48001)
    seen = np.empty(0,dtype="V60")
    manifest = {}
    with tables.open_file(path) as h:
        nodes = sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)
        months = sorted({n.name[1:7] for n in nodes})
        mapping = {int(i):name for name,i in nodes[0].get_enum("APP")}
        assert len(months)==12
        for split,period in zip(("train","val","test"),(months[:6],months[6:8],months[8:])):
            records=[]; removed=0; scanned=[]; before=0
            for mo in period:
                days=[n for n in nodes if n.name[1:7]==mo]
                for at in np.linspace(0,len(days)-1,6,dtype=int):
                    node=days[at]; r=node.read(); ids=np.arange(len(r))
                    if split=="train":
                        selected=[]
                        for c in np.unique(r["APP"]):
                            cand=ids[r["APP"]==c]; selected.extend(rng.choice(cand,min(len(cand),150),replace=False))
                        ids=np.array(selected)
                    else:
                        ids=rng.choice(ids,min(3500,len(ids)),replace=False)
                    r=r[ids]; x=canonical(r["PPI"][:,:3,:])
                    assert x.shape[1:]==(3,30)
                    ok=~np.isin(packet_key(x),seen)
                    if split!="train": ok &= np.isin(r["APP"],classes)
                    before+=len(r);removed+=len(r)-int(ok.sum()); r=r[ok];x=x[ok]
                    def matrix(names):
                        return np.column_stack([r[k] for k in names]).astype("f4")
                    raw=matrix(FIELDS)
                    assert raw.shape[1]==37
                    flags=["FLAG_CWR","FLAG_CWR_REV","FLAG_ECE","FLAG_ECE_REV","FLAG_PSH_REV","FLAG_RST","FLAG_RST_REV","FLAG_FIN","FLAG_FIN_REV"]
                    # The TLS v1 flags are boolean features in official DataZoo.
                    fl=matrix(flags) if protocol=="tls" else np.zeros((len(r),9),"f4")
                    extra=matrix(["PPI_LEN","PPI_ROUNDTRIPS","PPI_DURATION","FLOW_ENDREASON_IDLE","FLOW_ENDREASON_ACTIVE","FLOW_ENDREASON_OTHER"])
                    records.append(dict(x=x.astype("i4"),s=raw,extra=extra,flags=fl,y=r["APP"],day=np.full(len(r),int(node.name[1:])),b=r["BYTES"].astype("f8")+r["BYTES_REV"].astype("f8")))
                    scanned.append(node.name[1:])
            d={k:np.concatenate([r[k] for r in records]) for k in records[0]}
            if split=="train":
                classes=np.array([c for c,n in zip(*np.unique(d["y"],return_counts=True)) if n>=20])
                inds=np.concatenate([rng.choice(np.flatnonzero(d["y"]==c),min((d["y"]==c).sum(),1250),replace=False) for c in classes])
                d={k:v[inds] for k,v in d.items()}
                (out/"classes.json").write_text(json.dumps([mapping[int(c)] for c in classes],indent=2))
            key=packet_key(d["x"])
            assert not np.isin(key,seen).any()
            seen=np.union1d(seen,key)
            d["y"]=np.searchsorted(classes,d["y"]).astype("i4")
            assert np.isfinite(d["s"]).all() and np.isfinite(d["extra"]).all() and (d["s"]>=0).all()
            np.savez_compressed(out/f"{split}.npz",**d)
            manifest[split]=dict(rows=len(key),days=scanned,eligible_sampled_rows=before,excluded_prior_pattern_or_untrained_label=removed,support=np.bincount(d["y"],minlength=len(classes)).tolist())
            print(protocol,split,len(key),len(classes),flush=True)
    (out/"split.json").write_text(json.dumps(manifest,indent=2))

if __name__=="__main__":
    collect(sys.argv[1])
