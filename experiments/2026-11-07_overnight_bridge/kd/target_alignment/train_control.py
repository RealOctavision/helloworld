"""Within-true-service and actual UTC-month permutation of the original teacher's probabilities."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from unittest.mock import patch
AREA=Path(__file__).resolve().parent
KD=AREA.parent
sys.path.insert(0,str(KD))
from setup_kd import BANK, BASE, MODES, SEEDS, atomic_npz, blocks, byte_hash, np, rc, setup, timestamp, torch
import train as current

LEGACY_PATH=KD/"provenance/train_original.py"
spec=importlib.util.spec_from_file_location("unaltered_diagonal_kd",LEGACY_PATH)
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


def canonical_hash(values):
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def create_bank(seed):
    old=rc.read(BANK/f"receipt_s{seed}.json")
    target=BANK/f"targets_s{seed}.npz"
    assert rc.sha(target)==old["target_sha256"]
    with np.load(target) as d:
        ids,y,group_month,q=[d[k] for k in ("id","y","month","probs")]
    months=[]
    off=0
    for i,(_,source) in enumerate(blocks(seed)):
        assert rc.sha(source)==old["blocks"][i]["dataset_sha256"]
        with np.load(source) as d:
            n=len(d["id"])
            np.testing.assert_array_equal(d["id"],ids[off:off+n]);np.testing.assert_array_equal(d["y"],y[off:off+n])
            ords=d["time_first"].astype("datetime64[s]").astype("datetime64[M]").astype("i8")
            month=(1970+ords//12)*100+ords%12+1
            months.append(month)
        off+=n
    month=np.concatenate(months)
    assert off==len(y) and len(np.unique(ids))==len(ids)
    rng=np.random.default_rng(2026110700+seed)
    donor=np.full(len(q),-1,dtype="i8")
    groups=[]
    for ym in np.unique(month):
        for c in np.unique(y):
            indices=np.flatnonzero((month==ym)&(y==c))
            assert len(indices)>0
            order=rng.permutation(indices)
            donor[order]=np.roll(order,1)
            np.testing.assert_array_equal(np.sort(donor[indices]),indices)
            fixed=int((ids[indices]==ids[donor[indices]]).sum())
            assert fixed==(1 if len(indices)==1 else 0)
            groups.append(dict(month=int(ym),label=int(c),n=len(indices),self_donor=fixed))
    np.testing.assert_array_equal(np.sort(donor),np.arange(len(q)))
    np.testing.assert_array_equal(y,y[donor]);np.testing.assert_array_equal(month,month[donor])
    q2=q[donor].copy()
    # Bijection on each stratum proves exact preservation of entire row vectors.
    # Compute numerical summaries independently for an auditable secondary check.
    max_mean=0.;max_entropy=0.;max_conf=0.
    for g in groups:
        ix=np.flatnonzero((month==g["month"])&(y==g["label"]))
        q1=q[ix].astype("f8");qs=q2[ix].astype("f8")
        max_mean=max(max_mean,float(np.max(abs(q1.mean(0)-qs.mean(0)))))
        h=lambda x:-np.sum(x*np.log(np.maximum(x,1e-100)),axis=1)
        max_entropy=max(max_entropy,float(abs(h(q1).mean()-h(qs).mean())))
        max_conf=max(max_conf,float(abs(q1.max(1).mean()-qs.max(1).mean())))
    assert max(max_mean,max_entropy,max_conf)<1e-12
    path=AREA/f"bank/targets_s{seed}.npz"
    atomic_npz(path,id=ids,y=y,month=group_month,probs=q2)
    index=AREA/f"bank/donor_s{seed}.npz"
    atomic_npz(index,id=ids,donor_index=donor,donor_id=ids[donor],actual_utc_month=month,original_group=group_month,label=y)
    rec=dict(protocols=rc.sha(KD/"PROTOCOL.md"),sub_protocol=rc.sha(AREA/"PROTOCOL.md"),
        seed=seed,source_sha256=rc.sha(target),target_sha256=rc.sha(path),row_pairing_sha256=rc.sha(index),
        rng_seed=2026110700+seed,n=len(y),month_sources=sorted(np.unique(month).tolist()),groups=groups,
        min_group_size=min(g["n"] for g in groups),singleton_count=sum(g["n"]==1 for g in groups),
        fixed_points=int((ids==ids[donor]).sum()),identical_probability_vectors=int(np.all(q==q2,axis=1).sum()),
        argmax_different=int((q.argmax(1)!=q2.argmax(1)).sum()),
        row_l1_mean=float(np.mean(np.sum(abs(q-q2),axis=1))),
        max_stratum_component_mean_difference=max_mean,max_stratum_entropy_mean_difference=max_entropy,
        max_stratum_confidence_mean_difference=max_conf,ids_sha256=byte_hash(ids),labels_sha256=byte_hash(y))
    rc.dump(AREA/f"bank/receipt_s{seed}.json",rec)
    return rec


class InitialStateCaptured(Exception):
    pass


def optimizer_signature(optimizer):
    groups=[]
    for g in optimizer.param_groups:
        desc={k:v for k,v in g.items() if k!="params"}
        desc["ordered_parameters"]=[dict(shape=tuple(p.shape),dtype=str(p.dtype),initial_sha256=byte_hash(p.detach().cpu().numpy())) for p in g["params"]]
        groups.append(desc)
    assert len(optimizer.state)==0
    return canonical_hash(dict(class_name=type(optimizer).__qualname__,groups=groups,initial_state=[]))


def optimizer_probe(source,arm):
    native=torch.optim.AdamW
    captured=[]
    def intercept(*args,**kwargs):
        opt=native(*args,**kwargs)
        captured.append(optimizer_signature(opt))
        raise InitialStateCaptured()
    try:
        with patch.object(torch.optim,"AdamW",intercept):
            legacy.fit(source,arm)
    except InitialStateCaptured:
        assert len(captured)==1
    else:raise AssertionError("Legacy initializer unexpectedly completed")
    return captured[0]


def fit(source):
    rec=create_bank(source)
    old=rc.read(KD/"lock.json")["checkpoints"][str(source)]
    assert old["CE"]["script_sha256"]==old["KD"]["script_sha256"]==rc.sha(LEGACY_PATH)
    same=[optimizer_probe(source,m) for m in ("CE","KD")]
    lr_hash=hashlib.sha256()
    captured=[];steps=[0]
    native=torch.optim.AdamW
    def observe(*args,**kwargs):
        opt=native(*args,**kwargs)
        captured.append(optimizer_signature(opt))
        def on_step(optimizer,step_args,step_kwargs):
            a,b=optimizer.param_groups
            lr_hash.update(struct.pack("!dd",a["lr"],b["lr"]))
            steps[0]+=1
        opt.register_step_pre_hook(on_step)
        return opt
    with patch.object(current,"BANK",AREA/"bank"),patch.object(torch.optim,"AdamW",observe):
        current.fit(source,"KD",checkpoint_dir=AREA/"checkpoints")
    assert len(captured)==1 and same[0]==same[1]==captured[0]
    expected=hashlib.sha256()
    for step in range(1,1501):
        mult=.25+.75*.5*(1+math.cos(math.pi*(step-1)/3000))
        expected.update(struct.pack("!dd",.00006*mult,.0002*mult))
    assert steps[0]==1500 and expected.digest()==lr_hash.digest()
    path=AREA/f"checkpoints/KD_s{source}.pt"
    shuffled=rc.read(path.with_suffix(".json"))
    assert shuffled["targets_sha256"]==rec["target_sha256"]
    for label in ("CE","KD"):
        assert all(shuffled[k]==old[label][k] for k in ("parent_hash","stream","threads","parameters"))
    return dict(seed=source,bank_receipt_sha256=rc.sha(AREA/f"bank/receipt_s{source}.json"),
        original_optimizer_initial_sha256=dict(CE=same[0],KD=same[1]),shuffled_optimizer_initial_sha256=captured[0],
        original_schedule_sha256=expected.hexdigest(),observed_shuffled_schedule_sha256=lr_hash.hexdigest(),
        actual_optimizer_steps=steps[0],stream=shuffled["stream"],parent_sha256=shuffled["parent_hash"],
        native_receipt_sha256=rc.sha(path.with_suffix(".json")),new_checkpoint_sha256=rc.sha(path),
        old_checkpoint_sha256={m:old[m]["checkpoint_sha256"] for m in ("CE","KD")})


if __name__=="__main__":
    setup()
    assert rc.sha(AREA/"PROTOCOL.md")=="1080035d2234e880dc70d71c0daabf14f3b83647f8d83dc2385b6b61d6815f86"
    if (AREA/"lock.json").exists():raise RuntimeError("Already locked")
    reports={s:fit(s) for s in SEEDS}
    rc.dump(AREA/"lock.json",dict(locked=timestamp(),protocol=rc.sha(AREA/"PROTOCOL.md"),source_lock=rc.sha(KD/"lock.json"),
         code=rc.sha(Path(__file__)),legacy_code=rc.sha(LEGACY_PATH),shared_fit_code=rc.sha(KD/"train.py"),sources=reports,
         selection="none; post-hoc fixed control, reused XS April/May and S May only"))
