"""Shared definitions for the matched final replay stage. All writes stay in this study."""
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
HIST = ROOT / "side_experiments/2026-11-05_temporal_robustness"
BASE = HIST / "mixed20"
sys.path.insert(0, str(HIST))
import replay_core as rc

SEEDS = (301, 302)
MODES = ("CE", "KD", "hint")
HISTORY = (202406, 202408, 202410)
BANK = OUT / "cache"


def setup():
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)


def blocks(seed):
    yield "recent", BASE / f"recent_{seed}.npz"
    for month in HISTORY:
        yield f"history_{month}", BASE / f"history_{month}.npz"


def byte_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def weights_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
