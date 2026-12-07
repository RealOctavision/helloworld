"""Cross source teacher/parent and final-stage RNG, keeping original diagonal fits."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from setup_kd import MODES, OUT, SEEDS, rc, setup
from train import fit

RNG_SEEDS=tuple(range(301,306))
CROSS=OUT/"crossed"


def directory(source,training_seed):
    return OUT/"ckpt" if source==training_seed else CROSS/f"ckpt/{source}_{training_seed}"


def run():
    assert rc.sha(CROSS/"PROTOCOL.md")=="b456cab49a3bf0adc789b165ecad1a4fa44290c7a3df01f81a9f4c608b4c8f51"
    assert rc.read(OUT/"lock.json")["code"]["train.py"]==rc.sha(OUT/"provenance/train_original.py")
    if (CROSS/"lock.json").exists():
        raise RuntimeError("Checkpoints already locked")
    for source in SEEDS:
        for seed in RNG_SEEDS:
            if seed==source:
                continue
            cell=directory(source,seed)
            for mode in MODES:
                path=cell/f"{mode}_s{source}.pt"
                if path.with_suffix(".json").exists():
                    rec=rc.read(path.with_suffix(".json"))
                    assert rec["checkpoint_sha256"]==rc.sha(path)
                    assert (rec["seed"],rec["training_seed"],rec["mode"])==(source,seed,mode)
                    assert rec["script_sha256"]==rc.sha(OUT/"train.py")
                    continue
                print("Cross source",source,"replay",seed,"arm",mode,flush=True)
                fit(source,mode,training_seed=seed,checkpoint_dir=cell)


if __name__=="__main__":
    setup()
    run()
