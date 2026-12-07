from pathlib import Path
import hashlib
import json
import numpy as np
import tables
from domains import domains, map_sni

HERE=Path(__file__).resolve().parent
H5=HERE.parent/"2026-11-18_quic_tls_comparison/public_data/CESNET-QUIC22-XS.h5"
SEED=2026111846

def prepare():
    rng=np.random.default_rng(SEED)
    ys,xs,ids=[],[],[]
    with tables.open_file(H5) as h:
        for day in range(14,21):
            tab=h.get_node(f"/flows/D202211{day}")
            for i in range(0,tab.nrows,65536):
                r=tab.read(i,i+65536)
                names,ix=np.unique(r["QUIC_SNI"],return_inverse=True)
                y=np.array([map_sni(s) for s in names],dtype="i2")[ix]
                keep=y>=0
                x=r["PPI"][keep].copy()
                x[:,0]=np.clip(x[:,0],0,65000)
                x[:,2]=np.clip(x[:,2],1,1500)
                x*= (x[:,1]!=0)[:,None,:]
                assert np.all(x==x.astype("i4"))
                xs.append(x.astype("i4"));ys.append(y[keep]);ids.append(r["ID"][keep])
    x=np.concatenate(xs);y=np.concatenate(ys);ids=np.concatenate(ids)
    assert len(np.unique(ids))==len(ids)
    counts=np.bincount(y,minlength=2000)
    chosen={}
    train=np.flatnonzero(y<1000)
    chosen["train"]=train
    for name,lo in [("val",1000),("test",1500)]:
        pool=np.flatnonzero((y>=lo)&(y<lo+500))
        freq=np.bincount(y[pool],minlength=2000)
        # Proportional query with at least one example per represented class. Reserve one database row.
        qq=[]; remaining=[]; rate=min(.35,20000/len(pool))
        for label in range(lo,lo+500):
            rows=rng.permutation(pool[y[pool]==label])
            if len(rows)<2:continue
            n=min(len(rows)-1,max(1,round(len(rows)*rate)))
            qq.extend(rows[:n]);remaining.extend(rows[n:])
        q=np.array(qq);remaining=np.asarray(remaining)
        # One per class for coverage, then square-root frequency weighting.
        db0=np.array([remaining[np.flatnonzero(y[remaining]==j)[0]] for j in np.unique(y[remaining])])
        rest=np.setdiff1d(remaining,db0)
        w=freq[y[rest]].astype(float)**-.5
        db=np.r_[db0,rng.choice(rest,size=min(len(rest),20000-len(db0)),replace=False,p=w/w.sum())]
        chosen[name+"_db"]=db;chosen[name+"_q"]=q
    all_idx=np.concatenate(list(chosen.values()));assert len(np.unique(all_idx))==len(all_idx)
    manifest={"source_sha256":hashlib.file_digest(H5.open("rb"),"sha256").hexdigest(),"seed":SEED,"classes":domains,
              "counts":counts.tolist(),"groups":{}}
    for k,ix in chosen.items():
        np.savez(HERE/(k+".npz"),x=x[ix].astype('i4'),y=y[ix],ids=ids[ix])
        manifest["groups"][k]={"rows":len(ix),"labels":len(np.unique(y[ix])),"row_id_sha256":hashlib.sha256(ids[ix].tobytes()).hexdigest()}
    (HERE/"pilot_split.json").write_text(json.dumps(manifest,indent=2))
    print(manifest["groups"],flush=True)

if __name__=="__main__":prepare()
