"""Check every cached distribution using the archive's 512-row head batch boundaries."""
from setup_kd import BANK, BASE, OUT, SEEDS, blocks, np, rc, setup, timestamp


def verify(source,return_probs=False):
    rec=rc.read(BANK/f"receipt_s{source}.json")
    path=BANK/f"targets_s{source}.npz"
    assert rec["target_sha256"]==rc.sha(path)
    with np.load(path) as d:
        ids=d["id"]
        stored=d["probs"]
    teacher=rc.Teacher("mixed20",source)
    refs=np.empty_like(stored)
    offset=0;carry_f=None;carry_q=None
    for i,(name,_) in enumerate(blocks(source)):
        path=BASE/f"features_{name}_{source}.npz"
        assert rec["blocks"][i]["cache_sha256"]==rc.sha(path)
        with np.load(path) as z:
            f=z["f"];q=z["q"];part_ids=z["id"]
        carry_rows=0 if carry_q is None else len(carry_q)
        np.testing.assert_array_equal(ids[offset+carry_rows:offset+carry_rows+len(f)],part_ids)
        if carry_rows:
            needed=512-carry_rows
            f0=np.concatenate((carry_f,f[:needed]))
            q0=np.concatenate((carry_q,q[:needed]))
            refs[offset:offset+512]=teacher.from_features(f0,q0)
            offset+=512
            f=f[needed:];q=q[needed:]
        end=(len(f)//512)*512
        for j in range(0,end,4096):
            size=min(4096,end-j)
            refs[offset:offset+size]=teacher.from_features(f[j:j+size],q[j:j+size])
            offset+=size
        carry_f=f[end:].copy();carry_q=q[end:].copy()
    if len(carry_f):
        refs[offset:]=teacher.from_features(carry_f,carry_q)
        offset+=len(carry_f)
    assert offset==len(stored)
    delta=np.abs(refs-stored)
    diff=delta.max(1)
    assert diff.max()<2e-5
    report=dict(rows=offset,probabilities=stored.size,rows_with_any_bit_difference=int((diff>0).sum()),
                mismatch_argmax=int((refs.argmax(1)!=stored.argmax(1)).sum()),max_abs=float(diff.max()),
                mean_abs=float(delta.mean()),rows_over_one_millionth=int((diff>1e-6).sum()),
                input_sha256=rec["target_sha256"],largest_affected_rows=np.argsort(-diff)[:8].tolist())
    return (report,refs) if return_probs else report


if __name__=="__main__":
    setup()
    result={s:verify(s) for s in SEEDS}
    rc.dump(OUT/"cache/full_target_verification.json",dict(utc=timestamp(),results=result,
        calculation="Teacher.from_features on archived f,q at original concatenated 512-row head batch boundaries. Current single CPU thread; original archive used two."))
    print(result)
