"""Cross-lane ID/exact canonical-PPI exposure ledger. No scores or predictions are read."""
import os
import sys
import time
from datetime import datetime,timezone

import numpy as np

from shared import HERE,ROOT,RESEARCH,DATA,Q1,DEV,SEEDS,replay,array_hash,save_csv,save_json
from selection import MONTHS,pop_path

sys.path.insert(0,str(RESEARCH/"review"))
from audit_expanded_exposure import canonical_rows

AUDIT=HERE/"audit"
PREP=ROOT/"experiments/2026-10-30_midterm_restart/prepared/google_included20"
BITS={"replay_q1_fit":1,"replay_q1_select":2,"school_pair":4,"school_full":8,"rolling_origin":16}
MIX_BITS=1|2|4


def sources():
    for s in SEEDS:
        for p in (Q1/f"fit_{s}.npz",Q1/f"old_fit_{s}.npz",DATA/f"recent_{s}.npz"):
            yield "replay_q1_fit",p,None
    for m in ("202406","202408","202410"):
        yield "replay_q1_fit",DATA/f"history_{m}.npz",None
    for p in [Q1/"validation.npz",*[DATA/f"val_{m}.npz" for m in DEV],
              ROOT/"experiments/2026-11-02_overnight_scaling/retry_20261102/inputs/google_included20_validation.npz"]:
        yield "replay_q1_select",p,None
    for p in sorted(PREP.glob("development_seed*.npz"))+[PREP/"validation.npz"]:
        yield "school_pair",p,None
    for s in (201,202):
        yield "school_pair",PREP/f"main_seed{s}.npz",200
    for s in range(201,206):
        yield "school_full",PREP/f"main_seed{s}.npz",None
    temporal=HERE.parent/"temporal_labels/data"
    selected=sorted(temporal.glob("20*_mix3_16000.npz"))+sorted(temporal.glob("20*_recent_4000.npz"))
    assert len(selected)==12
    for p in selected: yield "rolling_origin",p,None


def run():
    AUDIT.mkdir(exist_ok=True,parents=True)
    rid,rppi={},{}
    source_rows=[]
    for group,p,bound in sources():
        with np.load(p) as z:
            x,y,ids=z["X"],z["y"],z["id"]
            if bound is not None:
                sel=z["rank"]<bound
                x,y,ids=x[sel],y[sel],ids[sel]
        bit=BITS[group]
        for i,key in zip(ids,canonical_rows(x)):
            i=int(i)
            rid[i]=rid.get(i,0)|bit
            rppi[key]=rppi.get(key,0)|bit
        source_rows.append(dict(group=group,path=str(p.relative_to(ROOT)),select="all" if bound is None else f"rank<{bound}",
                                n=len(ids),sha256=replay.sha(p),ordered_ids=array_hash(ids)))
    save_csv(AUDIT/"sources.csv",source_rows)
    result=[]
    files={}
    for m in MONTHS:
        path=pop_path(m)
        with np.load(path) as z: x,y,ids=z['X'],z['y'],z['id']
        via_id=np.fromiter((rid.get(int(i),0) for i in ids),'u1',count=len(ids))
        via_ppi=np.fromiter((rppi.get(k,0) for k in canonical_rows(x)),'u1',count=len(x))
        both=via_id|via_ppi
        keep_mixed=(both&MIX_BITS)==0
        keep_union=both==0
        assert (keep_union<=keep_mixed).all() and len(np.unique(ids))==len(ids)
        p=AUDIT/f"{m}.npz"
        tmp=p.with_suffix(".tmp")
        with tmp.open("wb") as o:
            np.savez_compressed(o,id=ids,y=y,via_id=via_id,via_ppi=via_ppi,keep_mixed=keep_mixed,keep_union=keep_union)
        os.replace(tmp,p)
        files[m]=dict(mask=str(p.relative_to(HERE.parent)),mask_sha256=replay.sha(p),query=str(path.relative_to(ROOT)),
                      input_sha256=replay.sha(path),rows=len(y),ordered_ids=array_hash(ids),ordered_labels=array_hash(y),
                      mixed_kept=int(keep_mixed.sum()),strict_union_kept=int(keep_union.sum()))
        for name,mask in {**BITS,'mixed_union':MIX_BITS,'all_union':sum(BITS.values())}.items():
            v=(both&mask)!=0
            result.append(dict(cohort=m,source=name,n=len(ids),via_id=int(((via_id&mask)!=0).sum()),
                               via_ppi=int(((via_ppi&mask)!=0).sum()),either=int(v.sum()),retained=int((~v).sum()),
                               dropped_by_class=','.join(map(str,np.bincount(y[v],minlength=20)))))
    save_csv(AUDIT/"overlap.csv",result)
    save_json(AUDIT/"ready.json",dict(utc=datetime.now(timezone.utc).isoformat(),code_sha256=replay.sha(HERE/"overlap.py"),
              populations=files,bits=BITS,mixed_bits=MIX_BITS,
              canonical_code_sha256=replay.sha(RESEARCH/"review/audit_expanded_exposure.py"),
              sources_sha256=replay.sha(AUDIT/"sources.csv"),overlap_sha256=replay.sha(AUDIT/"overlap.csv"),
              unique_reference_ids=len(rid),unique_reference_ppi=len(rppi),
              policy="keep_mixed excludes either original ID or exact int32 canonical 3x30 PPI shared with the mixed20 301+302 fit, selection, parent 201+202 school 4k, school development and validation. keep_union also excludes any school main seed up to 1000/class and all locally fitted rolling-origin train labels 701+702 (nested 1/4k covered by 16k). Same-cohort repeated PPI retained to preserve its frequency. This local cross-fit check does not audit the upstream 2022 public pretraining data or prove client/session disjointness."))
    print(files,flush=True)


if __name__=="__main__": run()
