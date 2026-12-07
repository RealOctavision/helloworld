"""Run in the dedicated Colab session. No Drive mount is required."""
from pathlib import Path
import os, shutil, subprocess, sys
base=Path("/content")
def launch(name,cmd,env=None):
    marker=base/(name+".pid")
    if marker.exists():return
    proc=subprocess.Popen(cmd,cwd=base,stdout=(base/(name+".log")).open("ab",buffering=0),
                          stderr=subprocess.STDOUT,start_new_session=True,env=env)
    marker.write_text(str(proc.pid))
print(subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True))
print("disk",round(shutil.disk_usage(base).free/2**30),"GiB")
launch("source",[sys.executable,"-u","source.py"])
launch("build_lightgbm",[sys.executable,"-m","pip","install","--target","/content/lgb_cuda","--no-deps",
       "--no-binary=lightgbm","--config-settings=cmake.define.USE_CUDA=ON",
       "--config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89","lightgbm==4.6.0"],
       {**os.environ,"CMAKE_BUILD_PARALLEL_LEVEL":"4"})
