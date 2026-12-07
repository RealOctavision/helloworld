from models import *
import argparse, hashlib, json, time
CACHE=HERE/"cache"
CACHE.mkdir(exist_ok=True)
def arr(d,k):return np.load(d/(k+".npy"),mmap_mode="r")
def prepare(part,t,m):
    d=DATA/part
    y=arr(d,"y");rng=np.random.default_rng({"train":19530,"calibration":19531,"selection":19532,"test":19533}[part])
    if part=="train":
        ids=np.unique(np.r_[rng.choice(len(y),48000,replace=False),np.concatenate([rng.choice(idx,min(len(idx),1800),replace=False) for c in range(53) if len(idx:=np.flatnonzero(y==c))])])
    else:
        ids=np.sort(rng.choice(len(y),{"calibration":70000,"selection":80000,"test":170000}[part],replace=False))
    target=CACHE/part
    target.mkdir(exist_ok=True)
    x=arr(d,"X");s=arr(d,"s");actual_id=arr(d,"id")[ids]
    np.save(target/"ix.npy",ids);np.save(target/"id.npy",actual_id);np.save(target/"y.npy",y[ids])
    if (d/"day.npy").exists():np.save(target/"day.npy",arr(d,"day")[ids])
    files={}
    with torch.inference_mode():
        for lo in range(0,len(ids),512):
            ix=ids[lo:lo+512];xx=x[ix].astype("f4");ss=s[ix]
            h,old=packet_parts(m,xx)
            z=teacher_scores(t,xx,ss)
            data=dict(h=h.numpy(),old=old.numpy(),base=basic(xx,ss),turn=turns(xx),z=z)
            for k,v in data.items():
                if k not in files:files[k]=np.lib.format.open_memmap(target/(k+".npy"),mode="w+",dtype="f4",shape=(len(ids),v.shape[1]))
                files[k][lo:lo+len(ix)]=v
            if lo%32768==0:print(part,lo,len(ids),flush=True)
    for f in files.values():f.flush()
    if part=="test":
        ref=np.load(EXP/"2026-11-18_report_followup/remote/fresh_results/always.npy",mmap_mode="r")[ids]
        agreement=float((files["z"].argmax(1)==ref).mean())
        assert agreement>.9999,agreement
    else:agreement=None
    (target/"ready.json").write_text(json.dumps(dict(n=len(ids),id_sha256=hashlib.sha256(actual_id.tobytes()).hexdigest(),teacher_label_agreement=agreement),indent=2))
if __name__=="__main__":
    setup(3);t=Predictor("whole_flow_with_ipt",version="new");m=old_student()
    for p in sys.argv[1:]:prepare(p,t,m)
