"""Load a locked 3-block student and classify canonical raw float32 [batch,3,30] PPI."""
import sys
from setup_kd import MODES, OUT, SEEDS, np, rc, torch, weights_hash
from lock_dev import load_model


def empty_prefix():
    sys.path.insert(0,str(rc.MIX))
    from common import Prefix
    return Prefix(20,3)


def load_student(source_seed=301, training_seed=None, method="selected"):
    if source_seed not in SEEDS:
        raise ValueError("Missing fully trained teacher/parent source")
    if training_seed is None:
        training_seed=source_seed
    cross_lock=rc.read(OUT/"crossed/lock.json")
    assert cross_lock["base_lock_sha256"]==rc.sha(OUT/"lock.json")
    if training_seed not in cross_lock["training_seeds"]:
        raise ValueError("Missing student replay seed")
    if method=="selected":
        method=cross_lock["deployment"]
    if method=="archive":
        return load_model(method,source_seed)
    if method not in MODES:
        raise ValueError(f"Unknown frozen method: {method}")
    rec=cross_lock["checkpoints"][f"{source_seed}_{training_seed}"][method]
    file=OUT/rec["checkpoint"]
    assert rc.sha(file)==rec["checkpoint_sha256"]
    model=empty_prefix()
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    assert weights_hash(model)==rec["model_hash"]
    return model.eval()


def predict(model, x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(3,30):
        raise ValueError("Use [N,3,30] in canonical channel order (IPT, direction, size)")
    if not len(x):
        return np.empty(0,dtype=np.int64)
    return rc.infer(model,x).argmax(axis=1)
