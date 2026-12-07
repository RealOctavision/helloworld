"""Lock and generate in-sample targets using the already trained strict deployment model."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fit import HERE, ROOT, INPUTS, sha, write_json
EXP=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from strict4k import StrictTeacher, public_encoder, features, SEEDS, validate_original, save_npz
sys.path.insert(0,str(EXP/"evaluation"))
from summarize import write_csv


def freeze():
    path=HERE/"protocol.json"
    if path.exists(): raise FileExistsError(path)
    primary=EXP/"training"
    p=json.loads((primary/"protocol.json").read_text())
    teacher=json.loads((HERE.parent/"strict/fit.json").read_text())
    assert sha(HERE/"model.py")==p["code_sha256"]["model.py"]
    # Same shared initial model and exact optimizer loop; only input target and output folder change.
    fit=(HERE/"fit.py").read_text().split("def train(seed, arm):")[1].split('if __name__')[0]
    assert fit==(primary/"fit.py").read_text().split("def train(seed, arm):")[1].split('if __name__')[0]
    write_json(path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),seeds=list(SEEDS),
        source_protocol_sha256=sha(primary/"protocol.json"),source_teacher_sha256=sha(HERE.parent/"strict4k.py"),
        strict_fit_sha256=sha(HERE.parent/"strict/fit.json"),strict_weights={
            str(s):teacher["seeds"][str(s)]["weights_sha256"] for s in SEEDS},
        inputs=p["inputs"],code_sha256={k:sha(HERE/k) for k in ("fit.py","model.py","targets.py")},
        batch_size=p["batch_size"],epochs=p["epochs"],warmup=p["warmup"],arm="B_strictInKD",
        kd="0.5 CE + 0.5 KL, temp 1. Same 1600 steps, paired batch orders/init with original B_strictKD and B_oldKD.",
        plan="Post-primary. Strict self-included targets use unchanged deployed KNN all 4000 (.75, k=8) plus full-sample trained logistic (.25). Strict primary targets used leave-query-out KNN and 5-fold OOF logistic. Compare in-vs-heldout target generation within strict teacher, then strict-in vs original fit M2 at same in-sample target convention. Cannot separate KNN self from logistic cross-fitting effects. Freeze before any new student metrics, no search, complete five checkpoint lock before heldout Apr/May and S."))
    print("frozen",sha(path),flush=True)


@torch.inference_mode()
def targets():
    p=json.loads((HERE/"protocol.json").read_text())
    assert sha(HERE.parent/"strict/fit.json")==p["strict_fit_sha256"]
    assert sha(HERE.parent/"strict4k.py")==p["source_teacher_sha256"]
    assert all(sha(HERE/k)==v for k,v in p["code_sha256"].items())
    if (HERE/"target_lock.json").exists(): raise FileExistsError("Targets already locked")
    encoder=public_encoder()
    rows,ck={},{}
    profiles=[]
    for s in SEEDS:
        source=INPUTS/f"google_included20_s{s}.npz"
        assert sha(source)==p["inputs"][source.name]
        weight=HERE.parent/"strict/weights"/f"s{s}.npz"
        assert sha(weight)==p["strict_weights"][str(s)]
        with np.load(source) as f: ids,y,x,old=f["id"],f["y"],f["X"],torch.from_numpy(f["teacher_logits"]).softmax(1).numpy()
        validate_original(s,ids,x,y)
        t=StrictTeacher.restore(s)
        z=features(encoder,x)
        with np.load(weight) as f:
            assert np.array_equal(f["id"],ids) and np.array_equal(y,f["y"])
            error=float(np.max(np.abs(f["support"]-z.numpy())))
        assert error<2e-5
        index=np.searchsorted(t.ids,ids)
        assert np.array_equal(t.ids[index],ids)
        pos_score=(z*t.support[index]).sum(1)
        # The deployed scorer accesses the unmasked support and uses the full-fit linear readout.
        new=np.concatenate([t.predict(v) for v in z.split(256)]).astype("f4")
        oof_file=HERE.parent/f"strict_s{s}.npz"
        assert sha(oof_file)==json.loads((HERE.parent/"strict/fit.json").read_text())["seeds"][str(s)]["targets_sha256"]
        with np.load(oof_file) as f: oof=f["probs"]; assert np.array_equal(f["id"],ids)
        assert np.all(new>0) and np.allclose(new.sum(1),1,atol=2e-6)
        for name,q in (("strict_in",new),("strict_loo_oof",oof),("M2_in",old)):
            profiles.append(dict(seed=s,source=name,accuracy_pct=100*(q.argmax(1)==y).mean(),
                true_mass_pct=100*q[np.arange(len(y)),y].mean(),max_mass_pct=100*q.max(1).mean(),
                entropy_nats=float((-q*np.log(q.clip(1e-30))).sum(1).mean())))
        out=HERE/"targets"/f"s{s}.npz"
        save_npz(out,id=ids,y=y,probs=new)
        ck[str(s)]=sha(out)
        rows[str(s)]=dict(max_embedding_error_vs_saved=error,min_self_similarity=float(pos_score.min()),
            changed_top1=int((new.argmax(1)!=oof.argmax(1)).sum()),mean_tv_from_strict_oof=float(np.abs(new-oof).sum(1).mean()/2))
    write_csv(HERE/"target_profiles.csv",profiles)
    write_json(HERE/"target_lock.json",dict(protocol_sha256=sha(HERE/"protocol.json"),targets_sha256=ck,seeds=rows))
    print("targets ready",rows,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("freeze","targets"))
    arg=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if arg.step=="freeze": freeze()
    else: targets()
