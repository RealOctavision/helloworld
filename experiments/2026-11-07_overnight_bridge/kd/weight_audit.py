"""All-coordinate weight inspection of the three paired final-stage training objectives."""
import sys
from collections import defaultdict
from pathlib import Path
from setup_kd import BASE, MODES, OUT, SEEDS, np, rc, setup, timestamp, torch
from fixed_assessment import save_csv
from frozen_kd import load_student


def bucket(name):
    if "cnn_ppi." in name:
        block=name.split("cnn_ppi.",1)[1].split(".",1)[0]
        return f"encoder_block_{int(block)+1}"
    if name.startswith("encoder."):
        return "encoder_stem_embeddings"
    if name.startswith("readout.classify"):
        return "readout_classify"
    return "readout_spatial"


def coordinate_shift(x,y):
    x=np.asarray(x,dtype=np.float64).ravel();y=np.asarray(y,dtype=np.float64).ravel()
    delta=y-x
    norm=np.linalg.norm(x)
    other=np.linalg.norm(y)
    return dict(n=len(delta),changed=int((delta!=0).sum()),above_one_millionth=int((abs(delta)>1e-6).sum()),
                sign_flips=int((x*y<0).sum()),mean_abs=float(abs(delta).mean()),rms=float(np.sqrt(np.mean(delta**2))),
                max_abs=float(abs(delta).max()),l2=float(np.linalg.norm(delta)),
                relative_l2=float(np.linalg.norm(delta)/norm) if norm>0 else "",
                cosine=float((x@y)/(norm*other)) if norm*other>0 else "")


def arrays(model):
    return {n:v.detach().cpu().numpy() for n,v in model.named_parameters()}


def audit():
    cross=rc.read(OUT/"crossed/lock.json")
    records=[];groups=[];teacher_records=[];classes_rows=[];buffers=[]
    sys.path.insert(0,str(rc.MIX))
    from common import Teacher
    service_names=rc.read(rc.HERE/"protocol.json")["cohorts"]["mixed20"]["classes"]
    for source in SEEDS:
        original=rc.student("mixed20",source,"prefix3")
        teacher=Teacher("mixed20",source)
        tparts={"fine_tuned":arrays(teacher.deep.backbone),"public":arrays(teacher.extractor.pub.backbone)}
        parent=arrays(original)
        assert sum(v.size for v in parent.values())==443528
        for seed in cross["training_seeds"]:
            mods={m:load_student(source,seed,m) for m in MODES}
            sets={m:arrays(mod) for m,mod in mods.items()}
            sets["parent"]=parent
            for mode,model in mods.items():
                left=dict(original.named_buffers());right=dict(model.named_buffers())
                assert left.keys()==right.keys()
                different={n:int((left[n]!=right[n]).sum()) for n in left if not torch.equal(left[n],right[n])}
                buffers.append(dict(source=source,training_seed=seed,arm=mode,
                    n_buffers=sum(v.numel() for v in left.values()),changed=sum(different.values()),tensors=different))
            for a,b in (("parent","CE"),("parent","KD"),("parent","hint"),("CE","KD"),("KD","hint")):
                assert sets[a].keys()==sets[b].keys()
                by_group=defaultdict(list)
                for n,x in sets[a].items():
                    y=sets[b][n]
                    st=coordinate_shift(x,y)
                    group=bucket(n)
                    records.append(dict(source=source,training_seed=seed,comparison=f"{a}_to_{b}",scope=group,
                                        tensor=n,shape="x".join(map(str,x.shape)),**st))
                    by_group[group].append(n)
                by_group["all"]=list(sets[a])
                for group,names in by_group.items():
                    x=np.concatenate([sets[a][n].ravel() for n in names]);y=np.concatenate([sets[b][n].ravel() for n in names])
                    groups.append(dict(source=source,training_seed=seed,comparison=f"{a}_to_{b}",scope=group,**coordinate_shift(x,y)))
                for i,service in enumerate(service_names):
                    pieces=[n for n in sets[a] if n.startswith("readout.classify.4.")]
                    x=np.concatenate([np.asarray(sets[a][n][i]).ravel() for n in pieces])
                    y=np.concatenate([np.asarray(sets[b][n][i]).ravel() for n in pieces])
                    classes_rows.append(dict(source=source,training_seed=seed,comparison=f"{a}_to_{b}",service=service,**coordinate_shift(x,y)))
            for modelname,state in sets.items():
                for tname,ref in tparts.items():
                    by_group=defaultdict(list)
                    for n,v in state.items():
                        if n.startswith("encoder.") and n[8:] in ref and ref[n[8:]].shape==v.shape:
                            by_group[bucket(n)].append(n)
                    for group,names in by_group.items():
                        x=np.concatenate([ref[n[8:]].ravel() for n in names])
                        y=np.concatenate([state[n].ravel() for n in names])
                        teacher_records.append(dict(source=source,training_seed=seed,model=modelname,teacher_branch=tname,
                            scope=group,**coordinate_shift(x,y)))
    area=OUT/"weights";area.mkdir(exist_ok=True)
    for name,data in (("by_parameter",records),("by_group",groups),("matching_teacher_layers",teacher_records),
                      ("by_service_output",classes_rows)):
        save_csv(area/f"{name}.csv",data)
    assert all(r["changed"]==0 for r in buffers),"Frozen CNN buffers changed"
    rc.dump(area/"receipt.json",dict(completed=timestamp(),crossed_lock_sha256=rc.sha(OUT/"crossed/lock.json"),
           parameters_per_student=443528,trained_checkpoints=30,buffers=buffers,
           comparisons="CE-to-KD and KD-to-hint are coordinate differences conditioning on identical RNG and common parameterization; teacher distances only cover same-shape encoder tensors. No weight-distance causal claim.",
           code_sha256=rc.sha(Path(__file__)),tables_sha256={p.name:rc.sha(p) for p in sorted(area.glob("*.csv"))}))


if __name__=="__main__":
    setup()
    audit()
