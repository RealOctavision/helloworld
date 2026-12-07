"""Capped September/December fit and full December late validation from parent source."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from assets import (CACHE, CLASSES, FIRST, HERE, ROOT, SEEDS, archive, dump, feature_block,
                    fingerprints, floats, replay, setup, sha)
from cohort import strict_mask
import json
import numpy as np
sys.path.append(str(ROOT/"research/2026-09-22_plan_support/data/.venv/lib/python3.12/site-packages"))
import tables
BASE=Path(__file__).resolve().parent


def fresh():
    aud = ROOT/"experiments/2026-10-28_data_audit"
    manifest=json.loads((aud/"manifest.json").read_text())
    meta=np.load(aud/"meta.npy",mmap_mode="r")[:manifest["selected_valid_rows"]]
    cache=np.load(aud/"ppi.npy",mmap_mode="r")
    specs=json.loads((FIRST/"data.json").read_text())
    codes=specs["codes"]; assert specs["classes"]==CLASSES
    source=ROOT/manifest["source"];assert source.stat().st_size==manifest["source_bytes"]
    rid=[]; feat=[]; ys=[]; date=[]
    enum_lookup=np.zeros(256,dtype="i8");enum_lookup[codes]=np.arange(len(codes))
    with tables.open_file(source,"r") as h:
        for day in np.unique(meta["day"]):
            month,k=divmod(int(day),100)
            if (month!=202412 and not(month==202409 and k<=25)):continue
            rows=np.flatnonzero((meta["day"]==day)&np.isin(meta["app"],codes))
            tab=getattr(h.root.flows,"D"+str(day))
            idcol=tab.col("ID");order=np.argsort(idcol); idx=order[np.searchsorted(idcol[order],meta["id"][rows])]
            np.testing.assert_array_equal(idcol[idx],meta["id"][rows])
            times=tab.col("TIME_FIRST")[idx]; last=tab.col("TIME_LAST")[idx]
            # Keep captures fully within a UTC day to remove boundary ambiguity.
            stamp=np.datetime64(f"{day//10000:04}-{day//100%100:02}-{day%100:02}","D").astype(int)*86400
            keep=(times>=stamp)&(last<stamp+86400);rows=rows[keep];idx=idx[keep]
            x=cache[rows].transpose(0,2,1).astype("i4")
            direction=x[:,1]; active=direction!=0
            x[:,0]=np.clip(x[:,0],0,65000);x[:,2]=np.clip(x[:,2],1,1500);x*=active[:,None]
            check=np.arange(0,len(rows),max(1,len(rows)//12))[:12]
            orig=tab.read_coordinates(idx[check],field="PPI").astype("i4")
            orig[:,0]=np.clip(orig[:,0],0,65000);orig[:,2]=np.clip(orig[:,2],1,1500);orig*= (orig[:,1]!=0)[:,None]
            np.testing.assert_array_equal(orig,x[check]);np.testing.assert_array_equal(tab.read_coordinates(idx,field="APP"),meta["app"][rows])
            rid.append(meta["id"][rows]);feat.append(x);ys.append(enum_lookup[meta["app"][rows]]);date.append(np.full(len(rows),day,dtype="i4"))
    ids, x, y, day=[np.concatenate(a) for a in (rid,feat,ys,date)]
    keys=fingerprints(x)
    with np.load(CACHE/"ever_seen.npz") as refs:
        keep,audit=strict_mask({"id":ids,"key":keys},refs)
        archive(BASE/"ever_seen.npz", **{k:np.unique(np.r_[refs[k],v]) for k,v in (("id",ids),("key",keys))})
    sets={"sept_fit":(day//100==202409),"dec_fit":((day//100==202412)&(day%100<=25)),"dec_dev":day%100>25}
    audit["source_sha256"]=manifest["source_sha256"]
    for tag,mask in sets.items():
        ix=np.flatnonzero(mask&keep);pre=np.bincount(y[ix],minlength=len(CLASSES));rnd=np.random.default_rng(8014)
        if tag!="dec_dev":
            ix=np.sort(np.concatenate([rnd.permutation(ix[y[ix]==c])[:6000] for c in range(len(CLASSES))]))
        archive(BASE/f"{tag}.npz",X=x[ix],id=ids[ix],key=keys[ix],day=day[ix],y=y[ix],features=np.concatenate(
                [feature_block(x[a]) for a in np.array_split(ix,max(1,len(ix)//5000))]))
        audit[tag]={"n":len(ix),"available":pre.tolist(),"kept":np.bincount(y[ix],minlength=len(CLASSES)).tolist(),
                    "days":np.unique(day[ix]).tolist(),"sha256":sha(BASE/f"{tag}.npz")}
    dump(BASE/"data.json",audit)


def signals():
    for seed in SEEDS:
        teacher=replay.Teacher("mixed20",seed)
        student=replay.Student("mixed20",seed,"prefix3")
        for tag in ("sept_fit","dec_fit","dec_dev"):
            dest=BASE/f"{tag}_{seed}.npz"
            if dest.exists(): continue
            with np.load(BASE/f"{tag}.npz") as z:
                x=z["X"].astype("f4")
                archive(dest, id=z["id"],teacher=floats(teacher.prob(x)),prefix3=floats(student.prob(x)))
            print("frozen scores", seed,tag,flush=True)


if __name__=="__main__":
    setup()
    if not (BASE/"data.json").exists():fresh()
    signals()
