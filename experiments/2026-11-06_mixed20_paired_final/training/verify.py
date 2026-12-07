"""Audit the paired fits and replay every selected checkpoint on February."""
from collections import defaultdict
import json
import statistics

import numpy as np
import torch

from fit import ARMS, HERE, INPUTS, evaluate, raw_hash, sha, write_json
from model import load_run


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.use_deterministic_algorithms(True)
    with np.load(INPUTS / "google_included20_validation.npz") as data:
        x, y = torch.from_numpy(data["X"]).float(), torch.from_numpy(data["y"])
        validation_ids = raw_hash(data["id"])
    protocol_hash = sha(HERE / "protocol.json")
    shared_fields = ("train_ids_sha256","initial_state_sha256","batch_order_sha256","parameters","steps")
    summaries=defaultdict(list)
    all_scores=[]
    max_error=0.
    for seed in range(201,206):
        common={}
        for arm in ARMS:
            path=HERE/"runs"/f"{arm}_s{seed}"
            meta=json.loads((path/"metrics.json").read_text())
            history=json.loads((path/"history.json").read_text())
            assert meta["arm"]==arm and meta["seed"]==seed
            assert meta["protocol_sha256"]==protocol_hash
            assert meta["validation_ids_sha256"]==validation_ids
            assert meta["parameters"]==49308 and meta["steps"]==1600
            assert len(history)==50 and [r["epoch"] for r in history]==list(range(1,51))
            winner=max(history,key=lambda r:(r["macro_f1"],-r["ce"],-r["epoch"]))
            assert winner==meta["selection"] and winner["epoch"]==meta["selected_epoch"]
            for key in shared_fields:
                common.setdefault(key,meta[key])
                assert common[key]==meta[key],(seed,arm,key)
            model=load_run(path)
            assert sum(p.numel() for p in model.parameters())==49308
            replay=evaluate(model,x,y)
            error=max(abs(replay[k]-winner[k]) for k in replay)
            max_error=max(max_error,error)
            if error>1e-7:
                raise ValueError(f"February replay mismatch {arm}, seed {seed}: {error}")
            restored_digest=sha(path/"best.pt")
            summaries[arm].append(winner["macro_f1"])
            all_scores.append({"seed":seed,"arm":arm,"selected_epoch":winner["epoch"],
                               "validation_macro_f1":replay["macro_f1"],"best_sha256":restored_digest,
                               "checkpoint_file_bytes":(path/"best.pt").stat().st_size})
    write_json(HERE/"verification.json",{
        "protocol_sha256":protocol_hash, "verified_fits":len(all_scores),
        "fields_identical_within_seed":list(shared_fields), "validation_rows":len(y),
        "February_replay_max_error_across_macro_f1_ce_accuracy":max_error,
        "mean_selected_validation_macro_f1":{k:statistics.mean(v) for k,v in summaries.items()},
        "runs":all_scores,
    })
    print(f"Verified {len(all_scores)} checkpoints and validation selections, largest replay error {max_error}.")


if __name__=="__main__":
    main()
