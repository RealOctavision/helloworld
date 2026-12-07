"""Score a single frozen student from the champion-teacher transfer comparison."""
import sys
from pathlib import Path
AREA=Path(__file__).resolve().parent
KD=AREA.parent
sys.path.insert(0,str(KD))
sys.path.insert(0,str(KD/"representations"))
from frozen_kd import empty_prefix, predict
from repr_model import Deployment
from setup_kd import SEEDS, rc, torch


def load_student(source_seed=301,method="selected"):
    if source_seed not in SEEDS:
        raise ValueError(source_seed)
    lock=rc.read(AREA/"lock.json")
    if method=="selected":
        method=lock["selected"]
    if method not in ("B","Bprime","M_old","M_new"):
        raise ValueError(method)
    rec=lock["artifacts"][str(source_seed)][method]
    path=KD/rec["path"]
    assert rc.sha(path)==rec["sha256"]
    if method in ("M_old","M_new"):
        return Deployment(source_seed,"M","KD",3000,.25,deployed=path)
    model=empty_prefix()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval()
