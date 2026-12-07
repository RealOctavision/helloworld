"""Paired CE/KD/KD+hint on the locked final 1,500-update stage."""
import argparse
import copy
import hashlib
import math
import time

from setup_kd import BANK, BASE, MODES, OUT, SEEDS, blocks, byte_hash, np, os, rc, setup, timestamp, torch, weights_hash
from select_blend import blend
import torch.nn.functional as F


def fit(seed, mode, *, training_seed=None, checkpoint_dir=None):
    if training_seed is None:
        training_seed=seed
    if checkpoint_dir is None:
        checkpoint_dir=OUT/"ckpt"
    bank = rc.read(BANK/f"receipt_s{seed}.json")
    assert bank["protocols"] == rc.sha(OUT/"PROTOCOL.md")
    target = BANK/f"targets_s{seed}.npz"
    assert rc.sha(target) == bank["target_sha256"]
    data = {}
    source_parts = []
    for _, path in blocks(seed):
        with np.load(path) as z:
            source_parts.append({k:z[k] for k in ("X","y","id","month")})
    for k in source_parts[0]:
        data[k] = np.concatenate([a[k] for a in source_parts])
    del source_parts
    with np.load(target) as z:
        for key in ("id", "y", "month"):
            np.testing.assert_array_equal(data[key],z[key])
        q = torch.from_numpy(z["probs"])
    if mode == "hint":
        hpath = BANK/f"hint_s{seed}.npz"
        assert rc.sha(hpath) == bank["hint_sha256"]
        with np.load(hpath) as z:
            np.testing.assert_array_equal(data["id"], z["id"])
            hints = torch.from_numpy(z["features"])
            projection = torch.from_numpy(z["projector"])

    historical = rc.read(BASE/"prefix3_selected.json")
    assert (historical["step"],historical["fraction"],historical["mode"]) == (1500,.75,"kd_w075")
    parent = rc.student("mixed20",seed,"prefix3")
    inputs, labels = torch.from_numpy(data["X"]), torch.from_numpy(data["y"])
    weights = rc.sample_weights(data)
    hashes = {k: hashlib.sha256() for k in ("batch_indices","jittered_inputs","dropout_state")}
    torch.manual_seed(training_seed+20261105)
    generator = torch.Generator().manual_seed(training_seed+20261105)
    model = copy.deepcopy(parent).requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params":model.encoder.parameters(),"lr":.00006},
        {"params":[p for name,p in model.named_parameters() if not name.startswith("encoder.")],"lr":.0002}
    ],weight_decay=.0005)
    rates = (.00006,.0002)
    activations = []
    if mode == "hint":
        hook = model.encoder.cnn_ppi[2].register_forward_hook(lambda mod,args,z: activations.append(z))

    samples = []
    start = time.perf_counter()
    for step in range(1,1501):
        schedule = .25+.75*.5*(1+math.cos(math.pi*(step-1)/3000))
        for group,rate in zip(optimizer.param_groups,rates):
            group["lr"]=rate*schedule
        idx = torch.multinomial(weights,128,replacement=True,generator=generator)
        batch = inputs[idx].clone()
        if step%2:
            noise=torch.randint(-8,9,batch[:,2].shape,generator=generator)
            batch[:,2]=torch.where(batch[:,1]!=0,(batch[:,2]+noise).clamp(1,1500),0)
        for key,v in (("batch_indices",idx),("jittered_inputs",batch),
                      ("dropout_state",torch.get_rng_state())):
            hashes[key].update(v.numpy().tobytes())
        model.train()
        logits = model(batch)
        ce = F.cross_entropy(logits,labels[idx],label_smoothing=.015)
        loss = ce
        kd = aux = None
        if mode != "CE":
            kd = (-q[idx]*logits.log_softmax(1)).sum(1).mean()
            loss = .65*ce+.35*kd
        if mode == "hint":
            assert len(activations)==1
            student_hint = projection@F.adaptive_avg_pool1d(activations.pop(),4)
            aux = (1-F.cosine_similarity(student_hint,hints[idx],dim=1,eps=1e-8)).mean()
            loss = loss+aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):
                a.lerp_(b,.02)
            for a,b in zip(ema.buffers(),model.buffers()):
                a.copy_(b)
        if step in (1,600,1500):
            samples.append(dict(step=step,ce=float(ce.detach()),
                                kd=float(kd.detach()) if kd is not None else None,
                                hint=float(aux.detach()) if aux is not None else None,
                                lr=optimizer.param_groups[0]["lr"]))
            print(seed,mode,step,samples[-1],round(time.perf_counter()-start,2),flush=True)

    if mode=="hint":
        hook.remove()
    parent_hash = weights_hash(parent)
    ema_hash = weights_hash(ema)
    state = blend(parent.state_dict(),ema.state_dict(),.75)
    model.load_state_dict(state)
    path=checkpoint_dir/f"{mode}_s{seed}.pt"
    if path.with_suffix(".json").exists():
        raise RuntimeError(f"Refusing to replace a completed fit: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)
    archive_file=BASE/f"prefix3_{seed}_kd_w075_1500.pt"
    assert rc.sha(archive_file)==historical["sha256"][str(seed)]
    old=torch.load(archive_file,map_location="cpu",weights_only=True)
    param_names=set(dict(model.named_parameters()))
    squared=ref_squared=0.
    max_abs=0.
    for k in param_names:
        v=state[k].double()
        ref=old[k].double()
        diff=v-ref
        squared+=float(diff.square().sum())
        ref_squared+=float(ref.square().sum())
        max_abs=max(max_abs,float(diff.abs().max()))
    rc.dump(path.with_suffix(".json"),dict(seed=seed,training_seed=training_seed,mode=mode,completed=timestamp(),
            parameters=sum(p.numel() for p in model.parameters()),
            parent_hash=parent_hash,ema_hash=ema_hash,model_hash=weights_hash(model),
            protocol_sha256=rc.sha(OUT/"PROTOCOL.md"),script_sha256=rc.sha(OUT/"train.py"),
            checkpoint_sha256=rc.sha(path),targets_sha256=bank["target_sha256"],
            hint_sha256=bank["hint_sha256"] if mode=="hint" else None,
            archive_kd_checkpoint_sha256=rc.sha(archive_file),
            vs_archived_KD_max_abs=max_abs,vs_archived_KD_relative_l2=(squared/ref_squared)**.5,
            stream={k:v.hexdigest() for k,v in hashes.items()},
            torch=str(torch.__version__),threads=torch.get_num_threads(),
            fit_seconds=time.perf_counter()-start,samples=samples))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=SEEDS,nargs="+",default=list(SEEDS))
    parser.add_argument("--mode",choices=MODES,nargs="+",default=list(MODES))
    args=parser.parse_args()
    setup()
    for seed in args.seed:
        for mode in args.mode:
            fit(seed,mode)
