"""Change only teacher targets in the locked final-stage recipe and fixed M residual recipe."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
from frozen_transfer import AREA, KD, Deployment, empty_prefix
from setup_kd import BASE, BANK, SEEDS, np, rc, setup, timestamp, torch
from lock_dev import load_model, pass_gate
import train as prefix_train
from repr_model import load_representation

REP=KD/"representations"
spec=importlib.util.spec_from_file_location("locked_representation_training",REP/"fit.py")
repr_fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(repr_fit)


def source_path(seed,view,loss,step):
    return AREA/f"checkpoints/{view}_{loss}_s{seed}_{step}.pt"


def record(path,model):
    return dict(path=str(path.relative_to(KD)),sha256=rc.sha(path),
               nn_parameters=sum(v.numel() for v in model.parameters()),file_bytes=path.stat().st_size)


def main():
    if (AREA/"lock.json").exists():
        raise RuntimeError("Selection already frozen")
    protocol=rc.sha(AREA/"PROTOCOL.md")
    assert protocol=="b72bb67c1d3d3c01e31a61566f47538679b002bbb40b92739ea000118d8a78c3"
    base_lock=rc.read(KD/"lock.json")
    repr_lock=rc.read(REP/"lock.json")
    assert repr_lock["selected"]=="M_CE_3000_0.25"
    (AREA/"checkpoints").mkdir(exist_ok=True)
    (AREA/"deployed").mkdir(exist_ok=True)
    teacher_lock=KD.parent/"teacher/extended/champion_lock.json"
    chosen=rc.read(teacher_lock)["champion"]
    assert (chosen["family"],chosen["step"],chosen["mix"])==("expanded_support",1600,.25)
    refs={};dev={};goals={};artifacts={}
    for source in SEEDS:
        rec=rc.read(AREA/f"bank/receipt_s{source}.json")
        assert rec["sub_protocol_sha256"]==protocol and rec["teacher_lock_sha256"]==rc.sha(teacher_lock)
        with patch.object(prefix_train,"BANK",AREA/"bank"):
            prefix_train.fit(source,"KD",checkpoint_dir=AREA/"checkpoints/base")
        pp=AREA/f"checkpoints/base/KD_s{source}.pt"
        trained=rc.read(pp.with_suffix(".json"))
        original=base_lock["checkpoints"][str(source)]["KD"]
        for k in ("parent_hash","stream","parameters","threads"):
            assert trained[k]==original[k]
        assert trained["targets_sha256"]==rec["target_sha256"] and original["targets_sha256"]==rec["old_target_sha256"]
        fresh=empty_prefix();fresh.load_state_dict(torch.load(pp,map_location="cpu",weights_only=True));fresh.eval()
        val={}
        for m in ("202407","202411","202503"):
            with np.load(BASE/f"val_{m}.npz") as z:
                y=z["y"];hard=rc.infer(fresh,z["X"]).argmax(1)
            val[m]=rc.metric(y,hard,20)
        dev[source]={"B":base_lock["dev"][str(source)]["KD"],"Bprime":val}
        art={"B":record(KD/f"ckpt/KD_s{source}.pt",fresh),"Bprime":record(pp,fresh)}
        # Fixed matched auxiliary contrast. Keep the original B backbone in both.
        with patch.object(repr_fit,"AREA",AREA):
            data,rv=repr_fit.prepare(source)
        old_norm=torch.load(REP/f"checkpoints/norm_s{source}.pt",weights_only=True)
        new_norm=torch.load(AREA/f"checkpoints/norm_s{source}.pt",weights_only=True)
        for n in old_norm:
            torch.testing.assert_close(old_norm[n],new_norm[n],atol=0,rtol=0)
        with np.load(AREA/f"bank/targets_s{source}.npz") as z:data["q"]=torch.from_numpy(z["probs"])
        with patch.object(repr_fit,"checkpoint",source_path):
            scores,init,stream=repr_fit.train(source,"M","KD",data,rv)
        del data,rv
        original_head=repr_lock["sources"][str(source)]
        assert original_head["initialization_sha256"]==init and original_head["sampler_stream_sha256"]==stream
        rk=repr_fit.key("M","KD",3000,.25)
        old_d=rc.read(REP/f"development_s{source}.json")["scores"][rk]
        dev[source].update(M_old=old_d,M_new=scores[rk])
        for name in ("M_old","M_new"):
            model=load_representation(source,rk)
            if name=="M_new":
                model.head.load_state_dict(torch.load(source_path(source,"M","KD",3000),map_location="cpu",weights_only=True))
            fname=AREA/f"deployed/{name}_s{source}.pt"
            repr_fit.dump_tensor(fname,model.state_dict())
            art[name]=record(fname,model)
        refs[source]=dict(soft_receipt_sha256=rc.sha(AREA/f"bank/receipt_s{source}.json"),
                         prefix_receipt_sha256=rc.sha(pp.with_suffix(".json")),
                         source_prefix_init=original["parent_hash"],source_sampler=original["stream"],
                         matched_M_init=init,matched_M_sampler=stream,matched_M_old_body=str(repr_lock["sources"][str(source)]["parent_checkpoint_sha256"]))
        artifacts[source]=art
        goals[source]=dict(Bprime=pass_gate(dev[source]["Bprime"],dev[source]["B"]),
                           M_new=pass_gate(dev[source]["M_new"],dev[source]["M_old"]))
        print("development",source,goals[source],flush=True)
    chosen="Bprime" if all(v["Bprime"]["passes"] for v in goals.values()) else "B"
    rc.dump(AREA/"lock.json",dict(locked=timestamp(),protocol_sha256=protocol,
            code={p:rc.sha(AREA/p) for p in ("fit_pair.py","cache_new.py","frozen_transfer.py")},
            teacher_champion_lock_sha256=rc.sha(teacher_lock),source_lock_sha256=rc.sha(KD/"lock.json"),
            source_crossed_sha256=rc.sha(KD/"crossed/lock.json"),source_repr_sha256=rc.sha(REP/"lock.json"),
            code_prefix=rc.sha(KD/"train.py"),code_M=rc.sha(REP/"fit.py"),references=refs,
            selected=chosen,predeclared=["B","Bprime","M_old","M_new"],dev=dev,gates=goals,artifacts=artifacts,
            remaining_holdout_policy="This study scores already reused XS April, XS May, weighted S May only. New S April/foreign evaluation owned by parent."))
    print("LOCKED",chosen,flush=True)


if __name__=="__main__":
    setup()
    main()
