"""Lock all predeclared matched students after development and before confirmation."""
import itertools

from setup_kd import BASE, HIST, MODES, OUT, SEEDS, np, rc, setup, timestamp, torch, weights_hash


def checkpoint(mode,seed):
    path=OUT/f"ckpt/{mode}_s{seed}.pt"
    receipt=rc.read(path.with_suffix(".json"))
    assert receipt["checkpoint_sha256"]==rc.sha(path)
    assert receipt["protocol_sha256"]==rc.sha(OUT/"PROTOCOL.md")
    return path,receipt


def load_model(mode,seed):
    if mode=="archive":
        return rc.Student("mixed20",seed,"prefix3").model
    model=rc.student("mixed20",seed,"prefix3")
    path,rec=checkpoint(mode,seed)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    assert weights_hash(model)==rec["model_hash"]
    return model.eval()


def pass_gate(a,b):
    march_gain=a["202503"]["natural"]-b["202503"]["natural"]
    uniform_floor=min(a[m]["uniform"]-b[m]["uniform"] for m in a)
    return {"march_gain":march_gain,"min_uniform_change":uniform_floor,
            "passes":bool(march_gain>0 and uniform_floor>=-.003)}


def main():
    if (OUT/"lock.json").exists():
        raise RuntimeError("Refusing to replace the development lock")
    records={}
    for seed in SEEDS:
        recs={mode:checkpoint(mode,seed)[1] for mode in MODES}
        assert all(a["stream"]==b["stream"] and a["parent_hash"]==b["parent_hash"]
                   and a["targets_sha256"]==b["targets_sha256"] for a,b in itertools.combinations(recs.values(),2))
        records[str(seed)]=recs
    manifest=rc.read(HIST/"data_manifest.json")["files"]
    vals={}
    for month in ("202407","202411","202503"):
        path=BASE/f"val_{month}.npz"
        assert rc.sha(path)==manifest[f"mixed20/{path.name}"]
        with np.load(path) as data:
            vals[month]=(data["X"],data["y"])
    dev={}
    parity={}
    for seed in SEEDS:
        by_arm={}
        preds={}
        for mode in (*MODES,"archive"):
            model=load_model(mode,seed)
            preds[mode]={m:rc.infer(model,x).argmax(1) for m,(x,y) in vals.items()}
            by_arm[mode]={m:rc.metric(y,preds[mode][m],20) for m,(x,y) in vals.items()}
        dev[str(seed)]=by_arm
        parity[str(seed)]={m:float(np.mean(preds["archive"][m]!=preds["KD"][m])) for m in vals}
        original=rc.read(BASE/"prefix3_selected.json")["scores"][str(seed)]
        for m in vals:
            # Batch and thread differences may perturb a near-tie, but we must reproduce the source metric.
            assert abs(original[m]["natural"]-by_arm["archive"][m]["natural"])<.0005
        print("dev",seed,{mode:round(100*rs["202503"]["natural"],4) for mode,rs in by_arm.items()},flush=True)
    gates={mode:{s:pass_gate(dev[s][mode],dev[s]["KD"]) for s in dev} for mode in ("CE","hint")}
    state={mode:all(x["passes"] for x in seed_gates.values()) for mode,seed_gates in gates.items()}
    out=dict(locked=timestamp(),protocol_sha256=rc.sha(OUT/"PROTOCOL.md"),
             source_protocol_sha256=rc.sha(HIST/"protocol.json"),
             source_confirmation_lock_sha256=rc.sha(BASE/"confirmation_lock.json"),
             code={n:rc.sha(OUT/n) for n in ["setup_kd.py","cache_targets.py","train.py","lock_dev.py"]},
             seeds=list(SEEDS),arms=list(MODES),checkpoints=records,dev=dev,gates=gates,
             take_hint=state["hint"],ce_development_alternative=state["CE"],
             archive_vs_replay_development_argmax_disagreement=parity)
    rc.dump(OUT/"lock.json",out)
    print("LOCKED",out["locked"],"hint gate",state["hint"],"CE alternative",state["CE"],flush=True)


if __name__=="__main__":
    setup()
    main()
