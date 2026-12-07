"""Produce each live champion probability; audit corresponding old branch and archive precision."""
import sys
from pathlib import Path
AREA=Path(__file__).resolve().parent
KD=AREA.parent
WORK=KD.parent/"teacher"
sys.path.insert(0,str(WORK))
import drive
drive.bind()
import extended
sys.path.insert(0,str(KD))
from setup_kd import BANK, BASE, SEEDS, atomic_npz, blocks, np, rc, setup, timestamp


def difference(a,b):
    dif=np.abs(np.asarray(a,dtype="f8")-np.asarray(b,dtype="f8"))
    return dict(rows=len(a),mean_abs=float(dif.mean()),max_abs=float(dif.max()),
                mean_row_l1=float(dif.sum(1).mean()),max_row_l1=float(dif.sum(1).max()),
                changed_rows=int((dif.max(1)>0).sum()),argmax_changed=int((a.argmax(1)!=b.argmax(1)).sum()))


def run(seed):
    lock=WORK/"extended/champion_lock.json"
    t=extended.Teacher(seed,"champion")
    assert (t.bank,t.cfg["step"],t.mix)==("expanded_support",1600,.25)
    old_receipt=rc.read(BANK/f"receipt_s{seed}.json")
    old_path=BANK/f"targets_s{seed}.npz"
    assert rc.sha(old_path)==old_receipt["target_sha256"]
    with np.load(old_path) as z:
        old={k:z[k] for k in ("id","month","y","probs")}
    all_q=[];all_base=[];all_matched=[];receipt=[]
    inner=t.base.from_features
    chunks=[]
    def capture(f,q):
        base=inner(f,q)
        chunks.append(base.copy())
        return base
    t.base.from_features=capture
    off=0
    for j,(name,path) in enumerate(blocks(seed)):
        assert rc.sha(path)==old_receipt["blocks"][j]["dataset_sha256"]
        with np.load(path) as z:
            x=z["X"];ids=z["id"]
            for k in ("id","month","y"):np.testing.assert_array_equal(z[k],old[k][off:off+len(x)])
        official=[];old_live=[]
        for i in range(0,len(x),4096):
            p=t.prob(x[i:i+4096])
            official.append(p)
            old_live.append(np.concatenate(chunks));chunks.clear()
        qnew=np.concatenate(official);b=np.concatenate(old_live)
        assert qnew.shape==b.shape==(len(x),20)
        assert np.isfinite(qnew).all() and np.isfinite(b).all() and qnew.min()>=0
        np.testing.assert_allclose(qnew.sum(1),1.,atol=1e-5)
        ix=np.linspace(0,len(x)-1,32,dtype=int)
        q_live=t.prob(x[ix]);chunks.clear()
        b_live=t.base.prob(x[ix]);chunks.clear()
        np.testing.assert_allclose(qnew[ix],q_live,atol=5e-5,rtol=5e-5)
        np.testing.assert_allclose(b[ix],b_live,atol=5e-5,rtol=5e-5)
        fp=BASE/f"features_{name}_{seed}.npz"
        assert rc.sha(fp)==old_receipt["blocks"][j]["cache_sha256"]
        with np.load(fp) as z:
            np.testing.assert_array_equal(z["id"],ids)
            f=z["f"]
        fitted=[]
        for i in range(0,len(f),4096):
            ft=(np.asarray(f[i:i+4096],dtype="f4")-t.base.mean.numpy())/t.base.std.numpy()
            fitted.append(rc.infer(t.head,ft,512))
        archive_q=old["probs"][off:off+len(x)]
        comparable=(1-t.mix)*archive_q+t.mix*np.concatenate(fitted)
        receipt.append(dict(block=name,rows=len(x),source_sha256=rc.sha(path),
                            old_live_vs_old_archived=difference(b,archive_q),
                            new_live_vs_new_same_archived_precision=difference(qnew,comparable),
                            teacher_signal=difference(qnew,archive_q)))
        all_q.append(qnew);all_base.append(b);all_matched.append(comparable)
        off+=len(x)
        print(seed,name,len(x),flush=True)
    assert off==len(old["id"])
    q=np.concatenate(all_q);old_live=np.concatenate(all_base);matched=np.concatenate(all_matched)
    dest=AREA/"bank";dest.mkdir(exist_ok=True)
    path=dest/f"targets_s{seed}.npz"
    atomic_npz(path,id=old["id"],month=old["month"],y=old["y"],probs=q)
    audit=dest/f"precision_s{seed}.npz"
    atomic_npz(audit,id=old["id"],old_live=old_live,champion_matched_precision=matched)
    rc.dump(dest/f"receipt_s{seed}.json",dict(protocols=rc.sha(KD/"PROTOCOL.md"),created=timestamp(),seed=seed,
        sub_protocol_sha256=rc.sha(AREA/"PROTOCOL.md"),teacher_lock_sha256=rc.sha(lock),
        inference_code_sha256=rc.sha(WORK/"extended.py"),resolved_evaluator=drive.bind().__file__,
        target_sha256=rc.sha(path),old_target_sha256=rc.sha(old_path),
        precision_audit_sha256=rc.sha(audit),n=off,blocks=receipt,
        new_teacher_minus_old_teacher=difference(q,old["probs"]),
        old_live_vs_old_archive=difference(old_live,old["probs"]),new_live_vs_new_matched=difference(q,matched)))


if __name__=="__main__":
    setup()
    for seed in SEEDS:
        run(seed)
