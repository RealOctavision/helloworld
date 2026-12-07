"""Recover official v2 columns and restore the row order of the original fit."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import tables

H = Path(__file__).resolve().parent
ROOT = H.parents[1] if len(H.parents)>1 else H
WEAK = H.parent/"2026-11-15_weak8_colab"
if (H/"augmentation_manifest.json").exists():WEAK=H
TARGET = H.parent/"2026-11-15_target90_colab"
FRESH = H.parent/"2026-11-18_report_followup/remote/fresh"
sys.path.insert(0, str(WEAK))
from prepare import canonical, group_hash, split, priority, FIELDS

M = ROOT/"side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5"
XS = ROOT/"research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5"
EXTRA = ["PPI_LEN","PPI_ROUNDTRIPS","PPI_DURATION","FLOW_ENDREASON_IDLE","FLOW_ENDREASON_ACTIVE","FLOW_ENDREASON_OTHER"]
META = json.loads((WEAK/"augmentation_manifest.json").read_text())
NRAW = 194296462

def arr(p):
    return np.load(p, mmap_mode="r")

def mmap(p, n, tail, dtype):
    return np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=(n,*tail))

def fingerprint(v):
    h=hashlib.sha256()
    for i in range(0,len(v),131072):
        h.update(np.asarray(v[i:i+131072],dtype="<i8").tobytes())
    return h.hexdigest()

def link(folder, alias, source):
    target=folder/(alias+".npy")
    if not target.exists():
        target.symlink_to(source)

def blocks(path):
    with tables.open_file(path) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            for i in range(0,node.nrows,65536):
                yield node.read(i,min(i+65536,node.nrows))

def matrix(r,fields):
    return np.column_stack([r[f] for f in fields]).astype("f4")

def collect_extra(source,folders):
    loc=np.zeros(NRAW+1,dtype="i4")
    destinations=[]
    offset=0
    for folder in folders:
        ids=arr(folder/"id.npy")
        assert not np.any(loc[ids])
        loc[ids]=np.arange(offset+1,offset+1+len(ids),dtype="i4")
        destinations.append((offset,mmap(folder/"extra.npy",len(ids),(6,),"f4"),arr(folder/"y.npy")))
        offset+=len(ids)
    done=np.zeros(offset,bool)
    for r in blocks(source):
        pos=loc[r["ID"]]-1
        for start,target,y in destinations:
            keep=(pos>=start)&(pos<start+len(y))
            if np.any(keep):
                take=pos[keep]; sub=r[keep]; row=take-start
                assert not np.any(done[take]) and np.array_equal(y[row],sub["APP"])
                target[row]=matrix(sub,EXTRA)
                done[take]=True
    assert done.all()
    for folder,(_,target,_) in zip(folders,destinations):
        target.flush()
        (folder/"ready.json").write_text(json.dumps(dict(rows=len(target),id_sha256=fingerprint(arr(folder/"id.npy")))))
        print(folder.name,"ready",len(target),flush=True)

def base():
    b=H/"base";v=H/"selection";c=H/"calibration"
    for f in (b,v,c):f.mkdir(exist_ok=True)
    for dest,src in ((b,TARGET/"large"),(v,WEAK/"data/selection")):
        for k in ["X","s","id","y"]:
            link(dest,k,src/("flowstats37.npy" if k=="s" and dest==b else k+".npy"))
    assert fingerprint(arr(b/"id.npy"))==META["old_training_ids_sha256"]
    if not (b/"ready.json").exists() or not (v/"ready.json").exists():
        collect_extra(M,[b,v])
    if not (c/"ready.json").exists():
        src=TARGET/"data";ix=arr(src/"calibration_indices.npy")
        assert np.all(arr(src/"split.npy")[ix]==1)
        for k in ["X","s","id","y"]:
            a=arr(src/("flowstats37.npy" if k=="s" else k+".npy"))
            dest=mmap(c/(k+".npy"),len(ix),a.shape[1:],a.dtype)
            for i in range(0,len(ix),32768):dest[i:i+32768]=a[ix[i:i+32768]]
            dest.flush()
        collect_extra(XS,[c])

def expanded():
    out=H/"train";test=H/"test"
    out.mkdir(exist_ok=True);test.mkdir(exist_ok=True)
    for k in ["X","s","id","y","day","bytes"]:
        link(test,k,FRESH/(k+".npy"))
    b=H/"base"
    ids=arr(b/"id.npy")
    old=np.zeros(NRAW+1,bool);old[ids]=True
    test_ids=arr(test/"id.npy");ti=np.zeros(NRAW+1,"i4");ti[test_ids]=np.arange(1,len(test_ids)+1,dtype="i4")
    test_extra=mmap(test/"extra.npy",len(test_ids),(6,),"f4");test_seen=np.zeros(len(test_ids),bool)
    from additions import Additions
    recovered=Additions()
    for r in blocks(H/"ORIG.h5"):
        rid=r["ID"]; pos=ti[rid]-1; keep=pos>=0
        if keep.any():
            i=pos[keep];assert not np.any(test_seen[i])
            test_seen[i]=True;test_extra[i]=matrix(r[keep],EXTRA)
        recovered.add(r,old[rid])
    assert test_seen.all();test_extra.flush()
    records=recovered.finish()
    for k,a in records.items():
        prefix=arr(b/(k+".npy"));target=mmap(out/(k+".npy"),len(ids)+len(a),prefix.shape[1:],prefix.dtype)
        target[:len(ids)]=prefix;target[len(ids):]=a;target.flush()
    sha=fingerprint(arr(out/"id.npy"))
    assert sha==META["new_training_ids_sha256"]
    assert np.array_equal(np.bincount(arr(out/"y.npy")),META["support"])
    assert not np.any(ti[arr(out/"id.npy")])
    (out/"ready.json").write_text(json.dumps(dict(rows=len(ids)+len(records["id"]),id_sha256=sha)))
    (test/"ready.json").write_text(json.dumps(dict(rows=len(test_ids),id_sha256=fingerprint(test_ids))))
    print("Original fit and test restored",sha,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("base","expanded"))
    args=parser.parse_args()
    (base if args.stage=="base" else expanded)()
