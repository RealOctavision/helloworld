"""Seal the prespecified crossed fit bank before the first final-population readout."""
from run import CROSS, MODES, OUT, RNG_SEEDS, SEEDS, directory, rc
from setup_kd import timestamp


def main():
    if (CROSS/"lock.json").exists():
        raise RuntimeError("Refusing to replace a crossed lock")
    base=rc.read(OUT/"lock.json")
    assert base["code"]["train.py"]==rc.sha(OUT/"provenance/train_original.py")
    checkpoints={}
    for source in SEEDS:
        distinct_streams=set()
        for seed in RNG_SEEDS:
            key=f"{source}_{seed}"
            modes={}
            for mode in MODES:
                path=directory(source,seed)/f"{mode}_s{source}.pt"
                rec=rc.read(path.with_suffix(".json"))
                assert rec["checkpoint_sha256"]==rc.sha(path)
                assert rec["stream"] and rec["seed"]==source and rec.get("training_seed",source)==seed and rec["mode"]==mode
                assert rec["protocol_sha256"]==base["protocol_sha256"]
                assert rec["parent_hash"]==base["checkpoints"][str(source)][mode]["parent_hash"]
                assert rec["targets_sha256"]==base["checkpoints"][str(source)][mode]["targets_sha256"]
                assert rec["hint_sha256"]==base["checkpoints"][str(source)][mode]["hint_sha256"]
                if seed==source:
                    assert rec==base["checkpoints"][str(source)][mode]
                else:
                    assert rec["script_sha256"]==rc.sha(OUT/"train.py")
                modes[mode]={**rec,"checkpoint":str(path.relative_to(OUT))}
            assert modes["CE"]["stream"]==modes["KD"]["stream"]==modes["hint"]["stream"]
            distinct_streams.add(modes["CE"]["stream"]["batch_indices"])
            assert len(set(r["model_hash"] for r in modes.values()))==3
            checkpoints[key]=modes
        assert len(distinct_streams)==len(RNG_SEEDS)
    files=["crossed/run.py","crossed/lock.py","crossed/PROTOCOL.md","frozen_kd.py","train.py","provenance/train_original.py","setup_kd.py"]
    output=dict(locked_utc=timestamp(),base_lock_sha256=rc.sha(OUT/"lock.json"),
                source_seeds=SEEDS,training_seeds=RNG_SEEDS,methods=MODES,
                deployment="hint" if base["take_hint"] else "KD",checkpoints=checkpoints,
                code={n:rc.sha(OUT/n) for n in files})
    rc.dump(CROSS/"lock.json",output)
    print("LOCKED",output["locked_utc"],len(checkpoints),"cells x",len(MODES),"methods",flush=True)


if __name__=="__main__":
    main()
