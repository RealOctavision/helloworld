from pathlib import Path
import os,subprocess,sys,shutil
import lightgbm as lgb
import numpy as np
h=Path("/content")
print("LightGBM",lgb.__version__,"nvcc",shutil.which("nvcc"),flush=True)
for engine in ["cuda","gpu"]:
    try:
        d=lgb.Dataset(np.random.default_rng(42).normal(size=(300,10)),label=np.arange(300)%3)
        b=lgb.train(dict(objective="multiclass",num_class=3,device_type=engine,verbosity=-1,
                         num_leaves=3,num_threads=2),d,num_boost_round=2)
        assert b.num_trees()==6
        (h/"gpu_engine.txt").write_text(engine)
        print("tested",engine,flush=True)
        break
    except Exception as exc:print(type(exc).__name__,str(exc)[:300],flush=True)
else:
    marker=h/"lightgbm_retry.pid"
    if not marker.exists():
        log=(h/"build_verbose.log").open("ab",buffering=0)
        args=[sys.executable,"-m","pip","install","-vv","--target","/content/lgb_cuda","--no-deps",
              "--no-binary=lightgbm","--config-settings=cmake.define.USE_CUDA=ON",
              "--config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89","lightgbm==4.6.0"]
        proc=subprocess.Popen(args,cwd=h,env={**os.environ,"CMAKE_BUILD_PARALLEL_LEVEL":"3"},
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        marker.write_text(str(proc.pid))
