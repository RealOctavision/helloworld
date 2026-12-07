"""Freeze, recalibrate with source-independent rank tables, and fit a single locked arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FACTOR = HERE.parent
SWAP = FACTOR / "continued_teacher_swap"
sys.path.insert(0, str(SWAP))
import train_swap as prior
from calibrate_fixed import calibrate
from factor_model import load_compact
from train_init import state_hash, train_arm

base = prior.original
sha, read, write = base.sha, prior.read, base.write
ARM = "I_strongWeights_KD_50"
SEEDS = tuple(range(201, 211))
DESIGN = HERE / "design_lock.json"
INITIAL = HERE / "initial_lock.json"
TRAINED = HERE / "training_lock.json"
TGT = SWAP / "target_lock.json"
MATCH = SWAP / "training_lock.json"


def folder(seed):
    return HERE / "runs" / f"s{seed}"


def target(seed):
    return SWAP / "targets" / f"s{seed}.npz"


def schema(model):
    return {k: [list(v.shape), str(v.dtype)] for k, v in model.state_dict().items()}


def freeze():
    if DESIGN.exists():
        raise FileExistsError(DESIGN)
    restored = inspect.getsource(calibrate).replace(
        "def calibrate(teacher,x,y,seed,fixed_ranks):", "def calibrate(teacher,x,y,seed):"
    ).replace("fixed_basis(targets,len(bk.ipt_bins),fixed_ranks)", "basis_and_budget(targets,len(bk.ipt_bins))")
    assert restored == inspect.getsource(base.calibrate)
    model_ref, tgts = read(MATCH)["outputs"], read(TGT)["outputs"]
    seeds = {}
    for s in SEEDS:
        p = prior.checked(s)
        ref, t = model_ref[str(s)], tgts[str(s)]
        old = load_compact(p["init"])
        cal = read(p["calibration"])
        assert ref["initial_sha256"] == sha(p["init"]) and ref["sha256"] == sha(SWAP/ref["checkpoint"])
        assert ref["soft_teacher_sha256"] == sha(p["strong"])
        assert ref["target_file_sha256"] == sha(target(s)) == t["file_sha256"]
        assert old.ranks == cal["ranks"] and len(old.ranks) == 16
        assert cal["n_params"] == ref["params"] == sum(p.numel() for p in old.parameters()) <= 139118
        assert cal["calibration_count"] == 640
        seeds[str(s)] = dict(ranks=old.ranks, params=ref["params"], graph=schema(old),
            cal_idx=cal["calibration_index_sha256"], ids=cal["train_ids_sha256"], val_ids=cal["validation_ids_sha256"],
            source=sha(p["strong"]), old_source=sha(p["teacher"]), old_initial=sha(p["init"]),
            target=sha(target(s)), ref=ref["sha256"], batch_indices=ref["batch_indices_sha256"])
    files = [HERE/"PROTOCOL.md", HERE/"calibrate_fixed.py", Path(__file__), FACTOR/"fit.py",
             FACTOR/"factor_model.py", FACTOR/"init_control/train_init.py", SWAP/"train_swap.py", MATCH, TGT, SWAP/"design_lock.json"]
    write(DESIGN, dict(utc=prior.utc(), arm=ARM, seeds=seeds, preserved_calibration_body=True,
        files_sha256={str(p.relative_to(base.ROOT)):sha(p) for p in files},
        validation_sha256=read(SWAP/"design_lock.json")["validation_sha256"]))


def checked(seed):
    d = read(DESIGN)
    assert all(sha(base.ROOT/k) == v for k, v in d["files_sha256"].items())
    p = prior.checked(seed)
    pack, _ = prior.train_rows(seed, p)
    return d["seeds"][str(seed)], p, pack


def initialize(seed):
    started = time.monotonic()
    s, p, rows = checked(seed)
    dest = folder(seed)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/"initial.json").exists():
        raise FileExistsError(dest/"initial.json")
    x, y = torch.from_numpy(rows["X"]).float(), torch.from_numpy(rows["y"]).long()
    old = load_compact(p["init"])
    if seed == 201:
        m = base.make_model("M2",20,seed,base.load_config(),load_pretrained=False)
        m.load_state_dict(torch.load(p["teacher"],map_location="cpu",weights_only=True)["model"])
        ref_model, ref_info = calibrate(m.eval(), x, y, seed, s["ranks"])
        assert ref_info["calibration_index_sha256"] == s["cal_idx"]
        assert ref_model.ranks == old.ranks and schema(ref_model) == schema(old)
        diffs = {k:(v.double()-old.state_dict()[k].double()).abs().max().item() for k,v in ref_model.state_dict().items()}
        assert max(diffs.values()) <= 1e-5, max(diffs.items(), key=lambda item: item[1])
        write(dest/"old_source_parity.json", dict(max_abs=max(diffs.values()), per_tensor_max_abs=diffs,
            rebuilt_state=state_hash(ref_model), old_state=state_hash(old)))
        del m, ref_model
    teacher = prior.load_full(p["strong"])
    compact, info = calibrate(teacher, x, y, seed, s["ranks"])
    assert s["source"] == sha(p["strong"]) and info["calibration_count"] == 640
    assert info["calibration_index_sha256"] == s["cal_idx"] and info["n_params"] == s["params"]
    assert info["ranks"] == old.ranks == compact.ranks and schema(compact) == s["graph"]
    assert torch.equal(compact.ipt_bins, old.ipt_bins)
    assert all(v.isfinite().all() for v in compact.state_dict().values())
    rng = np.random.default_rng(20261106 + seed)
    ix = np.concatenate([rng.choice(np.flatnonzero(rows["y"] == c),32,replace=False) for c in range(20)])
    assert base.arrsha(ix) == s["cal_idx"]
    changed = {}
    for name, v in compact.named_parameters():
        orig = old.state_dict()[name]
        delta = (v.detach().double() - orig.double())
        changed[name] = dict(old_sha256=base.arrsha(orig.numpy()), new_sha256=base.arrsha(v.detach().numpy()),
                             max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
    assert state_hash(old) != state_hash(compact)
    path = dest/"D0_strongFixedRanks.pt"
    base.save(path, compact, seed, 0, "D0_strongFixedRanks")
    assert state_hash(load_compact(path)) == state_hash(compact)
    write(dest/"initial.json", dict(seed=seed, design_sha256=sha(DESIGN), old_sha256=sha(p["init"]),
        new_sha256=sha(path), old_state=state_hash(old), new_state=state_hash(compact), changes=changed,
        shape_dtype_names_identical=True, schema=schema(compact), buffer_ipt_bins_identical=True,
        calibration_id_sequence_sha256=base.arrsha(rows["id"][ix]),strong_sha256=sha(p["strong"]),
        seconds=time.monotonic()-started, **info))
    print("initialized",seed,info["n_params"],flush=True)


def seal_initial():
    if INITIAL.exists():
        raise FileExistsError(INITIAL)
    outs = {}
    for s in SEEDS:
        m = read(folder(s)/"initial.json")
        assert m["new_sha256"] == sha(folder(s)/"D0_strongFixedRanks.pt")
        assert m["design_sha256"] == sha(DESIGN)
        outs[str(s)] = dict(file_sha256=sha(folder(s)/"initial.json"), **{k:m[k] for k in
            ("old_sha256","new_sha256","ranks","calibration_index_sha256","calibration_id_sequence_sha256",
             "shape_dtype_names_identical","n_params","strong_sha256","old_state","new_state")})
    parity = read(folder(201)/"old_source_parity.json")
    assert parity["max_abs"] <= 1e-5
    write(INITIAL,dict(utc=prior.utc(), design_sha256=sha(DESIGN), original_source_201_parity=parity, outputs=outs))


def fit(seed):
    s, paths, rows = checked(seed)
    d = folder(seed)
    if (d/"done.json").exists():
        raise FileExistsError(d/"done.json")
    staged = read(INITIAL)
    init = d/"D0_strongFixedRanks.pt"
    assert staged["design_sha256"] == sha(DESIGN) and staged["outputs"][str(seed)]["new_sha256"] == sha(init)
    assert staged["outputs"][str(seed)]["file_sha256"] == sha(d/"initial.json")
    ref = read(MATCH)["outputs"][str(seed)]
    t = read(TGT)["outputs"][str(seed)]
    assert sha(target(seed)) == s["target"] == ref["target_file_sha256"]
    with np.load(target(seed)) as f:
        assert np.array_equal(f["id"], rows["id"]) and np.array_equal(f["y"], rows["y"])
        logits = torch.from_numpy(f["logits"]).float()
    assert base.arrsha(logits.numpy()) == t["logits_sha256"] == ref["target_logits_sha256"]
    assert base.arrsha(rows["X"]) == ref["raw_input_sha256"] and base.arrsha(rows["id"]) == ref["ids_sha256"]
    assert base.arrsha(rows["y"]) == t["labels_sha256"]
    val = base.read_split("google_included20", "validation")
    assert base.arrsha(val["id"]) == s["val_ids"] and sha(base.SCHOOL/"prepared/google_included20/validation.npz") == read(DESIGN)["validation_sha256"]
    x, y = torch.from_numpy(rows["X"]).float(), torch.from_numpy(rows["y"]).long()
    vx, vy = torch.from_numpy(val["X"]).float(), torch.from_numpy(val["y"]).long()
    r = train_arm(ARM, init, seed, d, x, y, logits, vx, vy)
    for k in ("epochs","warmup","learning_rate","steps","batch_indices_sha256"):
        assert r[k] == ref[k]
    trained = load_compact(d/f"{ARM}.pt")
    assert trained.ranks == s["ranks"] and schema(trained) == s["graph"]
    r.update(seed=seed,params=s["params"],checkpoint=f"runs/s{seed}/{ARM}.pt",ranks=s["ranks"],
        design_sha256=sha(DESIGN),initial_lock_sha256=sha(INITIAL),target_file_sha256=sha(target(seed)),
        target_logits_sha256=t["logits_sha256"],soft_teacher_sha256=sha(paths["strong"]),initial_teacher_sha256=sha(paths["strong"]),
        calibration_index_sha256=s["cal_idx"],comparison_checkpoint_sha256=ref["sha256"],
        validation_ids_sha256=s["val_ids"],raw_input_sha256=ref["raw_input_sha256"],ids_sha256=ref["ids_sha256"])
    write(d/"done.json",r)
    print("fit",seed,r["epoch"],r["selected_val"]["f1"],flush=True)


def seal_fit():
    if TRAINED.exists():
        raise FileExistsError(TRAINED)
    outs = {}
    for s in SEEDS:
        r = read(folder(s)/"done.json")
        assert r["seed"] == s and r["sha256"] == sha(HERE/r["checkpoint"]) and r["arm"] == ARM
        assert r["design_sha256"] == sha(DESIGN) and r["initial_lock_sha256"] == sha(INITIAL)
        outs[str(s)] = r
    write(TRAINED,dict(utc=prior.utc(),design_sha256=sha(DESIGN),initial_lock_sha256=sha(INITIAL),
        same_target_control_lock_sha256=sha(MATCH),outputs=outs,cohorts=[[201,202,203,204,205],[206,207,208,209,210]]))


def run_seed(stage, seed):
    done = folder(seed)/("initial.json" if stage=="init" else "done.json")
    if done.exists():
        return
    with (HERE/f"{stage}_s{seed}.log").open("a") as log:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),stage,"--seed",str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    q=argparse.ArgumentParser()
    q.add_argument("action",choices=("freeze","init","fit","queue")); q.add_argument("--seed",type=int,choices=SEEDS)
    a=q.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.set_default_dtype(torch.float32)
    torch.backends.nnpack.set_flags(False)
    if a.action=="freeze":
        freeze()
    elif a.action=="init":
        initialize(a.seed)
    elif a.action=="fit":
        fit(a.seed)
    else:
        with ThreadPoolExecutor(3) as pool:
            if not INITIAL.exists():
                for _ in pool.map(lambda s:run_seed("init",s),SEEDS):
                    pass
                seal_initial()
            for _ in pool.map(lambda s:run_seed("fit",s),SEEDS):
                pass
        seal_fit()
