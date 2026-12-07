"""Run stage two and score locally as soon as a verified copy of the rows is available."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
import numpy as np
from rows import H,FRESH,META,arr,link,mmap,fingerprint,expanded

def from_cloud():
    source=H/"remote";manifest=json.loads((source/"restore_exports.json").read_text())
    for name,sha in manifest.items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==sha
    b=H/"base";tr=H/"train";te=H/"test"
    tr.mkdir(exist_ok=True);te.mkdir(exist_ok=True)
    for k in ["X","s","id","y","day","bytes"]:link(te,k,FRESH/(k+".npy"))
    n=META["rows"];no=META["old_rows"];nt=len(arr(te/"id.npy"))
    dst={}
    for k in ["X","s","extra","y","id"]:
        a=arr(b/(k+".npy"));d=mmap(tr/(k+".npy"),n,a.shape[1:],a.dtype);d[:no]=a;dst[k]=d
    extra=mmap(te/"extra.npy",nt,(6,),"f4")
    for prefix,start,total in [("addition",no,n),("freshcolumns",0,nt)]:
        pos=start
        for name in sorted(k for k in manifest if k.startswith(prefix+"_")):
            assert int(Path(name).stem.split("_")[-1])==pos-start
            with np.load(source/name) as z:
                count=len(z["extra"])
                for k in z.files:
                    a=extra if prefix=="freshcolumns" else dst[k]
                    a[pos:pos+count]=z[k]
            pos+=count
        assert pos==total
    for a in [extra,*dst.values()]:a.flush()
    assert fingerprint(dst["id"])==META["new_training_ids_sha256"]
    assert np.array_equal(np.bincount(dst["y"]),META["support"])
    for folder in [tr,te]:
        ids=arr(folder/"id.npy")
        (folder/"ready.json").write_text(json.dumps(dict(rows=len(ids),id_sha256=fingerprint(ids))))

if __name__=="__main__":
    if not (H/"train/ready.json").exists():
        while not (H/"ORIG.h5").exists() and not (H/"remote/inputs_downloaded.json").exists():time.sleep(10)
        if (H/"remote/inputs_downloaded.json").exists():from_cloud()
        else:expanded()
    while not (H/"v2/base.json").exists():time.sleep(10)
    for script,arg,marker in [("v2.py","train","v2/train.json"),("evaluate.py","v2","v2/result.json")]:
        if not (H/marker).exists():subprocess.run([sys.executable,"-u",str(H/script),arg],check=True)
