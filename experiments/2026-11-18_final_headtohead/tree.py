"""Full-pool, 53-way LightGBM with first-30 packet and whole-flow features."""
from pathlib import Path
import json, sys, time
import numpy as np
H=Path(__file__).resolve().parent
if (H/"lgb_cuda").exists():sys.path.insert(0,str(H/"lgb_cuda"))
sys.path.append(str(H.parent/"2026-11-15_weak8_colab/model_bundle"))
from features import features
import lightgbm as lgb

def design(x,s):
    return features(x,s,"with_ipt","hybrid")

def main():
    folder=H/"train";out=H/"lgb";out.mkdir(exist_ok=True)
    y=np.load(folder/"y.npy",mmap_mode="r");assert len(y)==4734409
    x=np.load(folder/"X.npy",mmap_mode="r");s=np.load(folder/"s.npy",mmap_mode="r")
    weights=len(y)/(53*np.bincount(y)[y])
    width=design(x[:4],s[:4]).shape[1]
    params=dict(objective="multiclass",num_class=53,learning_rate=.12,max_delta_step=3,num_leaves=15,
                min_data_in_leaf=12,max_bin=63,verbosity=-1,seed=4815,num_threads=6,
                device_type=(H/"gpu_engine.txt").read_text().strip() if (H/"gpu_engine.txt").exists() else
                   "cuda" if (H/"lgb_cuda/lightgbm").exists() else "cpu")
    if params["device_type"]=="gpu":params.update(gpu_use_dp=True)
    if params["device_type"]=="cpu":params.update(force_col_wise=True)
    if not (out/"train.bin").exists():
        a=np.lib.format.open_memmap(out/"features.npy",mode="w+",dtype="f4",shape=(len(y),width))
        for i in range(0,len(y),16384):a[i:i+16384]=design(x[i:i+16384],s[i:i+16384])
        a.flush()
        ds=lgb.Dataset(a,label=y,weight=weights.astype("f4"),params=params)
        ds.construct();ds.save_binary(str(out/"train.bin"))
        del ds,a
    ds=lgb.Dataset(str(out/"train.bin"),params=params)
    start=time.monotonic()
    class Progress:
        order=30;before_iteration=False
        def __call__(self,env):
            n=env.iteration+1
            if n in (1,5) or n%20==0:print("boost",n,round(time.monotonic()-start,1),flush=True)
            if n in (60,120,240):env.model.save_model(str(out/f"round{n}.txt"))
    try:
        m=lgb.train(params,ds,num_boost_round=240,callbacks=[Progress()])
    except lgb.basic.LightGBMError as exc:
        if params["device_type"]=="cpu" or "best_split_info" not in str(exc):raise
        print("GPU histogram split failed; retrying same rows and objective on CPU",flush=True)
        params.pop("gpu_use_dp",None)
        params.update(device_type="cpu",force_col_wise=True)
        ds=lgb.Dataset(str(out/"train.bin"),params=params)
        m=lgb.train(params,ds,num_boost_round=240,callbacks=[Progress()])
    assert m.num_trees()==240*53
    (out/"fit.json").write_text(json.dumps(dict(rows=len(y),features=width,params=params,rounds=240,
                    version=lgb.__version__,seconds=time.monotonic()-start),indent=2))
    print("TREE_FIT_DONE",flush=True)

if __name__=="__main__":main()
