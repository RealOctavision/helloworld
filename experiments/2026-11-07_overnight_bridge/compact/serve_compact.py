"""Load a validation-locked compact classifier. CPU canonical PPI [N,3,30] -> 20 scores."""
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from shared import replay


def load(seed,arm="representative"):
    lock=json.loads((HERE/"confirm_lock.json").read_text())
    assert replay.sha(HERE/"core_lock.json")==lock["prior_lock"]
    for f in ("shared.py","selection.py","train.py","lowrank.py","serve_compact.py"):
        assert replay.sha(HERE/f)==lock['code'][f],f
    row=lock["arms"][arm]
    if row["family"].startswith("tiny_"):
        from tiny import restore
        assert replay.sha(HERE/"tiny.py")==lock["code"]["tiny.py"]
        return restore(row,seed)
    if row["family"].startswith("residual_"):
        from residual import restore
        assert replay.sha(HERE/"residual.py")==lock['code']['residual.py']
        return restore(row,seed)
    from residual import restored_core
    return restored_core(row,seed)


def prob(x,seed,arm="representative"):
    return replay.infer(load(seed,arm),x)
