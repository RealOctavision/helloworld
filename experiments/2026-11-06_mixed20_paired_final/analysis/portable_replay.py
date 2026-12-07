"""Run the three locked mixed20 students against saved packet sequences, using CPU only."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from factor_model import load_compact
from model import PositionStudent

HERE = Path(__file__).resolve().parent


def read_input(ppi):
    channels = [ppi[name] for name in ("IPT_ms", "DIR", "SIZE_bytes")]
    if any(len(c) != 30 for c in channels):
        raise ValueError("Each of the three packet arrays must contain 30 values.")
    if any(type(v) is not int for c in channels for v in c):
        raise ValueError("Expected integer packet features.")
    intervals, dirs, sizes = channels
    n = sum(d != 0 for d in dirs)
    if not n or dirs[n:] != [0] * (30-n) or any(d not in (-1, 1) for d in dirs[:n]):
        raise ValueError("Use a nonempty contiguous prefix with directions +1 or -1.")
    if intervals[0] != 0 or any(not 0 <= t <= 65000 for t in intervals):
        raise ValueError("Expected first interval 0 and canonical milliseconds [0, 65000].")
    if any(not 0 <= b <= 1500 for b in sizes) or any(intervals[n:]) or any(sizes[n:]):
        raise ValueError("Expected canonical packet sizes and all-zero trailing padding.")
    return torch.tensor([channels], dtype=torch.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Optional JSON object with IPT_ms, DIR and SIZE_bytes.")
    args=p.parse_args()
    meta=json.loads((HERE/"cases.json").read_text())
    for name,expected in meta["files_sha256"].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected artifact digest: {name}")
    torch.set_num_threads(1)
    b=PositionStudent("B").eval()
    b.load_state_dict(torch.load(HERE/"position.pt",map_location="cpu",weights_only=True)["model"])
    models={"position_KD":b,"factorized_KD":load_compact(HERE/"compact.pt"),
            "long_KD":load_compact(HERE/"long_compact.pt")}
    examples=meta["cases"] if args.input is None else [{"ppi":json.loads(args.input.read_text())}]
    with torch.inference_mode():
        for item in examples:
            values=read_input(item["ppi"])
            print(f"흐름 {item.get('flow_id','사용자 입력')}  ·  유효 패킷 {int(values[0, 1].count_nonzero())}개")
            for name,model in models.items():
                prob, idx=model(values).softmax(1)[0].topk(3)
                top=[meta["classes"][i] for i in idx.tolist()]
                print(f"  {name:15} "+", ".join(f"{c} {s:.2%}" for c,s in zip(top,prob.tolist())))
                if "expected" in item and top[0] != item["expected"][name]:
                    raise AssertionError(f"Expected prediction differs for {name}.")
            if "true" in item:
                print(f"  자료의 정답       {item['true']}")

if __name__=="__main__":
    main()
