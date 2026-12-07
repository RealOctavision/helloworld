"""20-way adaptation of the existing bounded one-block TCNET student."""
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDENT_CODE = ROOT / "side_experiments/2026-11-06_overnight53/students"
sys.path.insert(0, str(STUDENT_CODE))
from student_middle import MiddlePrefix1

PUBLIC = ROOT / "research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth"
PUBLIC_HASH = "dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4"
ARMS = ("P_randomCE", "P_publicCE", "P_publicOldKD")


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_sha(state):
    h = hashlib.sha256()
    for k, t in sorted(state.items()):
        h.update(k.encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def build(seed, arm, restore_public=True):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed + 10000)
    model = MiddlePrefix1(classes=20)
    if restore_public and arm in ("P_publicCE", "P_publicOldKD"):
        if file_sha(PUBLIC) != PUBLIC_HASH:
            raise RuntimeError("Public weight source changed")
        state = torch.load(PUBLIC, weights_only=True, map_location="cpu")
        model.encoder.load_state_dict({
            k: state["backbone_model." + k] for k in model.encoder.state_dict()
        }, strict=True)
    return model


def load_prefix_run(path):
    path = Path(path)
    meta = json.loads((path / "metrics.json").read_text())
    if file_sha(path / "best.pt") != meta["best_sha256"]:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    checkpoint = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    model = build(checkpoint["seed"], checkpoint["arm"], False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
