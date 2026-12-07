from pathlib import Path
import importlib.util,subprocess,sys
h=Path("/content")
print("packages",{n:bool(importlib.util.find_spec(n)) for n in ["cuml","treelite","lightgbm","cupy","tables"]})
print("CUDA",subprocess.run(["nvcc","--version"],capture_output=True,text=True).stdout[-230:])
if not (h/"gpu_check.pid").exists():
    p=subprocess.Popen([sys.executable,"-u","cloud_gpu.py"],cwd=h,stdout=(h/"gpu_check.log").open("ab",buffering=0),
                      stderr=subprocess.STDOUT,start_new_session=True)
    (h/"gpu_check.pid").write_text(str(p.pid))
for n in ["source","gpu_check","build_verbose"]:
    p=h/(n+".log")
    if p.exists():print(n,p.read_text(errors="replace")[-550:])
