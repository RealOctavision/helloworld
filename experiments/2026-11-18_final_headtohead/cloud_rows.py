"""Restore indexed arrays in a single pass on the L4 machine."""
from pathlib import Path
import hashlib, json, time
import numpy as np
from rows import H, NRAW, META, EXTRA, FIELDS, canonical, group_hash, split, priority, blocks, matrix, mmap, fingerprint

def indices(name):
    sets=[]
    files=json.loads((H/"indices.json").read_text())
    for p in sorted(H.glob("index_"+name+"_*.npz")):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==files[p.name]
        with np.load(p) as z:sets.append((z["id"],z["y"]))
    return [np.concatenate(v) for v in zip(*sets)]

def export_parts(target,prefix,data):
    rows=len(data["extra"])
    for lo in range(0,rows,35000):
        p=H/f"{prefix}_{lo:08}.npz"
        np.savez_compressed(p,**{k:a[lo:lo+35000] for k,a in data.items()})
        target[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()

def main(reuse=False):
    from additions import Additions
    recovered=Additions()
    expected=json.loads((H/"restored_prefix.json").read_text()) if reuse else {}
    if (H/"cloud_ready.json").exists():return
    destinations=[];offset=0;loc=np.zeros(NRAW+1,"i4")
    for name in ["base","calibration","selection","test"]:
        ids,y=indices(name);n=len(y)
        assert np.all(loc[ids]==0)
        loc[ids]=np.arange(offset+1,offset+n+1)
        folder=H/("train" if name=="base" else name);folder.mkdir(exist_ok=True)
        total=META["rows"] if name=="base" else n
        data={k:(np.load(folder/(k+".npy"),mmap_mode="r+") if reuse else mmap(folder/(k+".npy"),total,shape,dt)) for k,shape,dt in
             [("X",(3,30),"i4"),("s",(37,),"f4"),("extra",(6,),"f4"),("y",(),"i2"),("id",(),"i8")]}
        if reuse:
            assert n==expected[name]["rows"]
            for k,sha in expected[name]["hashes"].items():
                dig=hashlib.sha256()
                for i in range(0,n,65536):dig.update(np.ascontiguousarray(data[k][i:min(n,i+65536)]))
                assert dig.hexdigest()==sha,(name,k)
            print("all stored columns verified",name,flush=True)
        else:data["id"][:n]=ids;data["y"][:n]=y
        destinations.append((name,offset,n,data))
        offset+=n
    done=np.full(offset,reuse,bool);nbase=destinations[0][2]
    start=time.monotonic();read=0
    for r in blocks(H/"ORIG.h5"):
        rid=r["ID"];p=loc[rid]-1
        for name,offset,n,data in ([] if reuse else destinations):
            m=(p>=offset)&(p<offset+n)
            if not m.any():continue
            pos=p[m];rows=pos-offset;rr=r[m]
            assert not done[pos].any() and np.array_equal(data["y"][rows],rr["APP"])
            done[pos]=True;data["X"][rows]=canonical(rr["PPI"]);data["s"][rows]=matrix(rr,FIELDS)
            data["extra"][rows]=matrix(rr,EXTRA)
        recovered.add(r,(p>=0)&(p<nbase))
        read+=len(r)
        if read//10000000!=(read-len(r))//10000000:print("scanned",read,round(time.monotonic()-start),flush=True)
    assert read==NRAW and done.all()
    records=recovered.finish()
    tr=destinations[0][3]
    for k in tr:tr[k][nbase:]=records[k]
    assert fingerprint(tr["id"])==META["new_training_ids_sha256"]
    assert np.array_equal(np.bincount(tr["y"]),META["support"])
    for name,_,__,d in destinations:
        for a in d.values():a.flush()
    print("matched training and evaluation rows",flush=True)
    (H/"cloud_ready.json").write_text(json.dumps(dict(train_id_sha256=fingerprint(tr["id"]),train_rows=len(tr["id"]))))
    package={}
    export_parts(package,"addition",{k:v[nbase:] for k,v in tr.items()})
    export_parts(package,"freshcolumns",{"extra":destinations[-1][3]["extra"]})
    (H/"restore_exports.json").write_text(json.dumps(package))
    print("exported inputs",len(package),flush=True)

if __name__=="__main__":
    import sys
    main("--reuse" in sys.argv)
