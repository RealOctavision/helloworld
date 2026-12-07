"""One fixed-protocol fit. This module never opens April/May samples."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import PositionStudent


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = ROOT / "experiments/2026-11-01_student_improvements/inputs"
TEACHERS = HERE.parent / "teachers"
ARMS = ("A_CE", "A_oldKD", "B_CE", "B_oldKD", "B_newKD", "B_strictKD", "C_lenCE")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_input(path):
    with np.load(path) as data:
        return {key: data[key] for key in ("id", "X", "y")}


def target_file(arm, seed):
    if arm == "B_strictKD":
        return TEACHERS / f"strict_s{seed}.npz"
    if arm == "B_newKD":
        return TEACHERS / "targets" / f"s{seed}.npz"
    return None


def load_target(arm, seed, path, train):
    if arm.endswith("CE"):
        return None, None
    if arm.endswith("oldKD"):
        with np.load(path) as data:
            logits = torch.from_numpy(data["teacher_logits"])
        probs = logits.softmax(dim=1)
    else:
        path = target_file(arm, seed)
        with np.load(path) as data:
            if not (np.array_equal(data["id"], train["id"]) and np.array_equal(data["y"], train["y"])):
                raise ValueError(f"New teacher IDs/labels do not match: {path}")
            probs = torch.from_numpy(data["probs"]).float()
    if (probs.shape != (4000, 20) or not probs.isfinite().all() or probs.min() < 0 or
            not torch.allclose(probs.sum(1), torch.ones(4000), atol=1e-5, rtol=0)):
        raise ValueError(f"Invalid teacher distribution: {path}")
    return probs, {"file": str(path.relative_to(ROOT)), "sha256": sha(path),
                   "probabilities_sha256": raw_hash(probs.numpy())}


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    logits = torch.cat([model(chunk) for chunk in x.split(256)])
    predictions = logits.argmax(1)
    confusion = torch.bincount(y * 20 + predictions, minlength=400).reshape(20, 20)
    denominator = (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    macro = (2 * confusion.diagonal().double() / denominator).mean().item()
    return {"macro_f1": macro, "ce": F.cross_entropy(logits, y).item(),
            "accuracy": (predictions == y).double().mean().item()}


def train(seed, arm):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.use_deterministic_algorithms(True)
    out = HERE / "runs" / f"{arm}_s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(f"Completed run already exists: {out}")
    protocol = json.loads((HERE / "protocol.json").read_text())
    for script in ("fit.py", "model.py"):
        if sha(HERE / script) != protocol["code_sha256"][script]:
            raise RuntimeError(f"Frozen source changed: {script}")
    path = INPUTS / f"google_included20_s{seed}.npz"
    val_path = INPUTS / "google_included20_validation.npz"
    for source in (path, val_path):
        if sha(source) != protocol["inputs"][source.name]:
            raise RuntimeError(f"Frozen source data changed: {source.name}")
    tr, va = read_input(path), read_input(val_path)
    if np.unique(tr["id"]).size != 4000 or not np.all(np.bincount(tr["y"], minlength=20) == 200):
        raise ValueError("Unexpected training budget")
    probs, target = load_target(arm, seed, path, tr)
    torch.manual_seed(10000 + seed)
    model = PositionStudent(arm[0])
    signature = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        signature.update(name.encode())
        signature.update(np.ascontiguousarray(tensor.numpy()).tobytes())
    x, y = torch.from_numpy(tr["X"]).float(), torch.from_numpy(tr["y"]).long()
    vx, vy = torch.from_numpy(va["X"]).float(), torch.from_numpy(va["y"]).long()
    batch_size = protocol["batch_size"]
    epochs, warm_epochs = protocol["epochs"], protocol["warmup"]
    steps = math.ceil(len(y) / batch_size)
    total, warm = steps * epochs, steps * warm_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    def factor(i):
        if i < warm:
            return (i + 1) / warm
        return .5 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    history, best = [], None
    selected = None
    order_digest = hashlib.sha256()
    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed * 100000 + epoch))
        order_digest.update(perm.numpy().tobytes())
        for ii in perm.split(batch_size):
            opt.zero_grad(set_to_none=True)
            logits = model(x[ii])
            loss = F.cross_entropy(logits, y[ii])
            if probs is not None:
                loss = .5 * loss + .5 * F.kl_div(F.log_softmax(logits, 1), probs[ii], reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            opt.step()
            sched.step()
        scores = evaluate(model, vx, vy)
        if not all(math.isfinite(value) for value in scores.values()):
            raise FloatingPointError("Non-finite validation output")
        history.append({"epoch": epoch + 1, **scores})
        rank = (scores["macro_f1"], -scores["ce"], -epoch)
        if best is None or rank > best:
            best, selected = rank, epoch + 1
            tmp = out / "best.tmp"
            torch.save({"model": model.state_dict(), "arm": arm, "mode": arm[0],
                        "seed": seed, "epoch": selected}, tmp)
            tmp.replace(out / "best.pt")
        if (epoch + 1) % 10 == 0:
            write_json(out / "progress.json", {"epoch":epoch + 1, "elapsed_seconds":time.monotonic()-start})
    write_json(out / "history.json", history)
    metrics = {"seed":seed, "arm":arm, "mode":arm[0], "torch":str(torch.__version__),
               "protocol_sha256":sha(HERE / "protocol.json"), "train_ids_sha256":raw_hash(tr["id"]),
               "validation_ids_sha256":raw_hash(va["id"]), "target":target,
               "initial_state_sha256":signature.hexdigest(), "batch_order_sha256":order_digest.hexdigest(),
               "selected_epoch":selected, "selection":history[selected - 1], "steps":total,
               "parameters":sum(p.numel() for p in model.parameters()), "best_sha256":sha(out / "best.pt"),
               "seconds":time.monotonic()-start}
    write_json(out / "metrics.json", metrics)
    print(f"{arm} seed={seed} selected={selected} val={best[0]:.4f} seconds={metrics['seconds']:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(201,206), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    train(args.seed, args.arm)
