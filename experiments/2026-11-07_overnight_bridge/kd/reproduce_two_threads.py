"""Re-run the unmodified original student optimization with original CPU thread count."""
import hashlib
import shutil
import time
from contextlib import ExitStack
from unittest.mock import patch
from setup_kd import BANK, BASE, HIST, OUT, SEEDS, np, rc, timestamp, torch, weights_hash
from verify_soft_bank import verify
from select_blend import blend
from fixed_assessment import cohort_data
import train_replay as legacy

REPORT=OUT/"provenance/two_threads"


class Step1500Reached(Exception):
    pass


def delta(reference,state):
    all_keys=state.keys()
    assert all_keys==reference.keys()
    count=diffcount=0;maxabs=ss=sref=0.
    for k in all_keys:
        left=reference[k].double()
        dif=state[k].double()-left
        count+=dif.numel();diffcount+=int((dif!=0).sum())
        maxabs=max(maxabs,float(dif.abs().max()))
        ss+=float(dif.square().sum());sref+=float(left.square().sum())
    return dict(scalars=count,unequal=diffcount,max_abs=maxabs,relative_l2=(ss/sref)**.5)


def run(source):
    tic=time.perf_counter()
    soft_check,actual_q=verify(source,return_probs=True)
    train,valid=rc.datasets("mixed20",source)
    with np.load(BANK/f"targets_s{source}.npz") as z:
        np.testing.assert_array_equal(train["id"],z["id"])
    # Only the original function's data provider and file destinations are changed.
    # The teacher probabilities have just been computed from its archived f,q using every
    # original contiguous head batch, including batches spanning the four source blocks.
    def data_provider(tag,s):
        assert (tag,s)==("mixed20",source)
        return train,valid,{"f":train["id"],"q":train["y"]},None
    class VerifiedTeacher:
        def __init__(self,tag,s):
            assert (tag,s)==("mixed20",source)
        def from_features(self,ids,labels):
            np.testing.assert_array_equal(ids,train["id"])
            np.testing.assert_array_equal(labels,train["y"])
            return actual_q
    real_save=torch.save
    def capture(state,path):
        expected=REPORT/"mixed20"
        assert path.parent==expected
        real_save(state,path)
        if path.name==f"prefix3_{source}_kd_1500.pt":
            raise Step1500Reached()
    with ExitStack() as stack:
        for obj,name,value in [(legacy,"HERE",REPORT),(legacy,"seeds",lambda _: [source]),
                               (legacy,"caches",data_provider),(legacy,"Teacher",VerifiedTeacher),(torch,"save",capture)]:
            stack.enter_context(patch.object(obj,name,value))
        try:
            legacy.train_student("mixed20","prefix3")
        except Step1500Reached:
            pass
        else:
            raise RuntimeError("Legacy capture failed to stop at step 1500")
    rawpath=REPORT/f"mixed20/prefix3_{source}_kd_1500.pt"
    traced=torch.load(rawpath,map_location="cpu",weights_only=True)
    oldpath=BASE/rawpath.name
    original=torch.load(oldpath,map_location="cpu",weights_only=True)
    parent=rc.student("mixed20",source,"prefix3")
    state=blend(parent.state_dict(),traced,.75)
    blendpath=REPORT/f"mixed20/prefix3_{source}_kd_w075_1500.pt"
    real_save(state,blendpath)
    archive=rc.Student("mixed20",source,"prefix3").model
    model=rc.student("mixed20",source,"prefix3");model.load_state_dict(state);model.eval()
    one=rc.student("mixed20",source,"prefix3")
    one.load_state_dict(torch.load(OUT/f"ckpt/KD_s{source}.pt",map_location="cpu",weights_only=True));one.eval()
    dev={};final={}
    for m,d in valid.items():
        p={name:rc.infer(mod,d["X"]).argmax(1) for name,mod in (("archive",archive),("cpu2",model),("cpu1",one))}
        dev[str(m)]={"rows":len(d["y"]),"cpu2_archive_unequal":int((p["archive"]!=p["cpu2"]).sum()),
                     "cpu1_archive_unequal":int((p["archive"]!=p["cpu1"]).sum()),
                     "F1":{k:rc.metric(d["y"],v,20)["natural"] for k,v in p.items()}}
    base_results=rc.read(OUT/"results/receipt.json")
    for pop in ("202504_reference","202505_reference","S_May"):
        x,y,ids,_,prior=cohort_data(pop)
        refp=OUT/f"results/{pop}_s{source}.npz"
        assert rc.sha(refp)==base_results["predictions_sha256"][refp.name]
        with np.load(refp) as z:
            np.testing.assert_array_equal(z["id"],ids)
            old_pred=z["archive"]
        # Only the new CPU2 reproduction is forwarded. Original archived reference
        # predictions above were already independently verified by the main readout.
        pred=rc.infer(model,x).argmax(1)
        final[pop]=dict(rows=len(y),cpu2_vs_archived_hard_disagreements=int(np.sum(pred!=old_pred)))
    return dict(seed=source,threads=torch.get_num_threads(),torch=str(torch.__version__),soft_targets=soft_check,
         raw_EMA_vs_original=delta(original,traced),blended_vs_original=delta(archive.state_dict(),state),
         blended_vs_cpu1=delta(one.state_dict(),state),model_state_sha256=weights_hash(model),
         archive_state_sha256=weights_hash(archive),cpu1_state_sha256=weights_hash(one),
         rerun_files={p.name:rc.sha(p) for p in (rawpath,blendpath)},
         original_files={p.name:rc.sha(p) for p in (oldpath,BASE/blendpath.name)},
         dev=dev,final_predictions=final,wall_s=time.perf_counter()-tic)


if __name__=="__main__":
    # The historical setup actually selected 2 intra-op threads and disabled NNPACK.
    rc.setup()
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/"mixed20").mkdir(exist_ok=True)
    shutil.copyfile(HIST/"protocol.json",REPORT/"protocol.json")
    results={}
    for source in SEEDS:
        results[source]=run(source)
        rc.dump(REPORT/f"receipt_s{source}.json",results[source])
        print("source",source,results[source]["blended_vs_original"],flush=True)
    rc.dump(REPORT/"receipt.json",dict(completed=timestamp(),legacy_training_code_sha256=rc.sha(HIST/"train_replay.py"),
         legacy_utility_sha256=rc.sha(HIST/"replay_core.py"),legacy_blend_sha256=rc.sha(HIST/"select_blend.py"),
         exact_loop="Unmodified train_replay.train_student, native CE+KD, saving EMA at 600 and 1500. Stop immediately after 1500th native save; cosine horizon 3000. Actual 2-thread target bank and genuine dev inference at step 600.",
         rows=results))
