"""Rebuild the original January source order & exact seed-201 extract before new seeds."""
from pathlib import Path
import json
import sys
import numpy as np
from teacher import HERE,ROOT,SCHOOL
from data import canonical,curate,load_config,read_split,sample_per_class,save_npz,digest,write_json

COHORT="google_included20"
def run():
    dest=HERE/"inputs";dest.mkdir(exist_ok=True)
    base=json.loads((SCHOOL/"prepared/manifest.json").read_text())
    cfg=load_config();audit_dir=(SCHOOL/cfg["audit_dir"]).resolve()
    assert digest(ROOT/cfg["source"])==base["source_sha256"]==cfg["source_sha256"]
    assert digest(audit_dir/"manifest.json")==base["audit_manifest_sha256"]
    for f in ("ppi.npy","meta.npy"):assert digest(audit_dir/f)==base["cache_sha256"][f]
    audit=json.loads((audit_dir/"manifest.json").read_text());co=cfg["cohorts"][COHORT]
    meta=np.load(audit_dir/"meta.npy",mmap_mode="r")[:audit["selected_valid_rows"]]
    ppi=np.load(audit_dir/"ppi.npy",mmap_mode="r")[:len(meta)]
    selection=np.flatnonzero((meta["month"]==audit["months"].index(cfg["months"]["train"])) & np.isin(meta["app"],co["codes"]))
    mm=meta[selection]
    y=np.full(len(mm),-1,dtype="i8")
    for label,code in enumerate(co["codes"]):y[mm["app"]==code]=label
    assert (y>=0).all()
    jan=dict(X=canonical(ppi[selection].transpose(0,2,1)),y=y,id=mm["id"],day=mm["day"],length=mm["length"])
    keep,audit_rows,details=curate(jan["X"],jan["y"],jan["id"])
    archive=SCHOOL/"prepared"/COHORT/"january_curation.npz"
    assert digest(archive)==base["artifacts"][f"{COHORT}/january_curation.npz"]
    with np.load(archive) as z:
        assert all(np.array_equal(z[k],a) for k,a in audit_rows.items())
    clean={k:a[keep] for k,a in jan.items()}
    results={}; compared=[]
    for seed in [201,206,207,208,209,210]:
        ix,rank=sample_per_class(clean["y"],max(cfg["budgets"]),seed,require_full=True)
        full={k:a[ix] for k,a in clean.items()}; full["rank"]=rank
        data={k:a[rank<200] for k,a in full.items()}
        assert np.array_equal(np.bincount(data["y"]),np.full(20,200))
        if seed==201:
            historical=read_split(COHORT,"main_seed201")
            assert set(historical)==set(full)
            for k,a in full.items():
                assert np.array_equal(historical[k],a) and historical[k].dtype==a.dtype,k
                compared.append(k)
            orig=read_split(COHORT,"main_seed201",200)
            assert all(np.array_equal(orig[k],a) for k,a in data.items())
            continue
        target=dest/f"s{seed}.npz"
        save_npz(target,**data);results[str(seed)]=digest(target)
    write_json(dest/"manifest.json",dict(files=results,cohort=COHORT,source_sha256=base["source_sha256"],cache=base["cache_sha256"],
        school_prepare_sha256=digest(SCHOOL/"data.py"),january_curation=details,cleaned_january_hash=digest(archive),
        seed201_all_fields_in_order_exact=compared,seed201_reference_all_20000=True,seed201_reference_rank200_exact=True,
        new_seeds=list(range(206,211)),sampling="Original call sample_per_class(clean,1000,seed,True); preserve original rank<200 per class"))
if __name__=="__main__":run()
