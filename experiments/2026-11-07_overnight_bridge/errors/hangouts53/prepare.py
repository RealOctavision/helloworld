"""TRAIN expert materials, independent hard-source challenge and frozen score packets."""
from hcore import *
from datetime import datetime,timezone
sys.path.append(str(ROOT/"research/2026-09-22_plan_support/data/.venv/lib/python3.12/site-packages"))
import tables
from calendar import monthrange

DATA=HERE/"data"
def train():
    y=np.load(EXP/"y.npy",mmap_mode="r");m=np.load(EXP/"month.npy",mmap_mode="r")
    ids=np.load(EXP/"id.npy",mmap_mode="r");x=np.load(EXP/"X.npy",mmap_mode="r");groups=group(y)
    info={}
    for seed in SEEDS:
        rnd=np.random.default_rng(611000+seed);parts=[]
        for month in np.unique(m):
            for g in range(5):
                pool=np.flatnonzero((groups==g)&(m==month))
                if g==4:
                    # Same allocation per non-rival service before round-robin borrowing.
                    buckets=[rnd.permutation(pool[y[pool]==k]) for k in np.unique(y[pool])]
                    items=[]
                    for j in range(1800):
                        if len(items)>=1800:break
                        items.extend(a[j] for a in buckets if j<len(a))
                    take=np.array(items[:1800],dtype="i8")
                else:take=rnd.permutation(pool)[:1800]
                parts.append(take)
        ix=np.sort(np.concatenate(parts));key=hashes(x[ix]);keep=unique(ids[ix])&unique(key);ix=ix[keep]
        # Stable assignment by identifier, not device/service/score. Split before any fit.
        hashes_id=np.array([int.from_bytes(hashlib.blake2b(int(v).to_bytes(8,"little"),digest_size=8).digest(),"little") for v in ids[ix]],dtype="u8")
        scale=hashes_id%5==0;z=dict(X=canon(x[ix]),y=y[ix],id=ids[ix],month=m[ix],scale=scale)
        save(DATA/f"train{seed}.npz",**z)
        info[str(seed)]={"n":len(ix),"train":int((~scale).sum()),"scale":int(scale.sum()),
                         "group_train":np.bincount(groups[ix][~scale],minlength=5).tolist(),
                         "group_scale":np.bincount(groups[ix][scale],minlength=5).tolist()}
    return info


def extra():
    # Representative underlying public source is checked independently from the mixed20 sample.
    spec=p.core.read(BENCH.parent/"inventory.json")
    path=ROOT/spec["source"];assert path.stat().st_size==3544625537
    known_ids=[np.load(EXP/"id.npy",mmap_mode="r")];known_keys=[hashes(np.load(EXP/"X.npy",mmap_mode="r"))]
    for tag in ("train","raw_202409","raw_202411","raw_202503"):
        with np.load(BENCH/f"data/{tag}.npz") as z:
            known_ids.append(z["id"]);known_keys.append(hashes(z["X"]))
    fid=np.unique(np.concatenate(known_ids));fkey=np.unique(np.concatenate(known_keys))
    out={}
    print("built source exclusion index",len(fid),flush=True)
    with tables.open_file(path,"r") as h:
        for month in (202409,202411):
            d0=datetime(month//100,month%100,1,tzinfo=timezone.utc).timestamp()
            d1=datetime(month//100,month%100+1,1,tzinfo=timezone.utc).timestamp()
            pool={}
            for day in range(1,monthrange(month//100,month%100)[1]+1):
                tag=f"D{month}{day:02}";node=h.root.flows._v_children.get(tag)
                # PyTables Group children is a proxy; getattr is authoritative for present key.
                if tag not in h.root.flows._v_children:continue
                node=getattr(h.root.flows,tag);labels=node.col("APP")
                ok=(node.col("TIME_FIRST")>=d0)&(node.col("TIME_LAST")<d1)
                for c in (H,*RIVALS):
                    ix=np.flatnonzero(ok&(labels==c))
                    pool.setdefault(c,[]).append(np.column_stack([np.repeat(day,len(ix)),ix]))
            rnd=np.random.default_rng(2879+month)
            got={}
            for c in (H,*RIVALS):
                a=np.vstack(pool[c]).astype("i8");take=a[rnd.permutation(len(a))[:(len(a) if c==H else 12000)]]
                for day,idx in take:got.setdefault(day,[]).append((idx,c,len(a)/len(take)))
            parts={k:[] for k in ("X","id","y","day","weight")}
            for day in sorted(got):
                node=getattr(h.root.flows,f"D{month}{day:02}")
                ix=np.array([r[0] for r in got[day]])
                y=np.array([r[1] for r in got[day]])
                np.testing.assert_array_equal(y,node.read_coordinates(ix,field="APP"))
                parts["X"].append(canon(node.read_coordinates(ix,field="PPI")));parts["id"].append(node.read_coordinates(ix,field="ID"))
                parts["y"].append(y);parts["weight"].append(np.array([r[2] for r in got[day]]))
                parts["day"].append(np.repeat(month*100+day,len(y)))
            rows={k:np.concatenate(v) for k,v in parts.items()};key=hashes(rows["X"])
            keep=~np.isin(rows["id"],fid)&~np.isin(key,fkey)&unique(rows["id"])&unique(key)
            out[str(month)]={"sampled":len(key),"kept":int(keep.sum()),"kept_by_service":{str(c):int((keep&(rows["y"]==c)).sum()) for c in (H,*RIVALS)}}
            save(DATA/f"extra{month}.npz",**{k:v[keep] for k,v in rows.items()})
    return out


def dev():
    p.core.setup(1);DATA.mkdir(exist_ok=True)
    if not (DATA/"manifest.json").exists():
        a=train();b=extra()
        for m in (202409,202411):
            d=p.core.load_data(f"val_{m}");save(DATA/f"val{m}.npz",**{k:d[k] for k in ("X","y","id","weight","day")})
        dump(DATA/"manifest.json",{"train":a,"challenge":b,
              "expanded":p.core.sha(p.original.OLD/"data_m/expanded_manifest.json"),
              "pretraining":"Public parent, 7 historical TRAIN months and March 19597 parent refresh. No March validation.",
              "seeded":{p.name:sha(p) for p in sorted(DATA.glob("*.npz"))}})
    for tag in ("val202409","val202411","extra202409","extra202411"):
        d=load(DATA/f"{tag}.npz")
        for seed in SEEDS:
            path=DATA/f"{tag}_{seed}.npz"
            if not path.exists():
                save(path,id=d["id"],**bases(d["X"],seed));print(tag,seed,flush=True)

def test():
    p.core.setup(1)
    assert (HERE/"selection.lock.json").exists()
    for pop in POPS:
        d=samples(pop);path=DATA/f"{pop}.npz"
        if not path.exists():save(path,**{k:d[k] for k in ("X","y","id","weight","day")})
        for seed in SEEDS:
            path=DATA/f"{pop}_{seed}.npz"
            if path.exists():continue
            q=bases(d["X"],seed)
            with np.load(ALL/f"predictions/{pop}_{seed}.npz") as z:
                np.testing.assert_array_equal(d["id"],z["id"])
                for m in MODELS:np.testing.assert_array_equal(q[m].argmax(1),z[m])
            save(path,id=d["id"],**q);print(pop,seed,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="dev":dev()
    elif sys.argv[1]=="test":test()
    else:raise RuntimeError("unknown phase")
