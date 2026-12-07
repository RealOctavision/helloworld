"""Time three full-size class rounds on a training-only slice; no test access."""
from pathlib import Path
import subprocess,sys
h=Path("/content")
code="""from tree import design,lgb
from pathlib import Path
import numpy as np,time
h=Path('/content');n=200000
y=np.load(h/'train/y.npy',mmap_mode='r')[:n];x=np.load(h/'train/X.npy',mmap_mode='r');s=np.load(h/'train/s.npy',mmap_mode='r')
a=np.concatenate([design(x[i:min(n,i+8192)],s[i:min(n,i+8192)]) for i in range(0,n,8192)])
print(a.shape,flush=True)
t=time.monotonic();params=dict(objective='multiclass',num_class=53,device_type='gpu',num_threads=6,num_leaves=15,max_bin=63,max_delta_step=3,learning_rate=.12,verbosity=-1)
ds=lgb.Dataset(a,label=y,params=params)
b=lgb.Booster(params,train_set=ds)
for k in range(3):b.update();print('round',k+1,time.monotonic()-t,flush=True)
"""
if not (h/"lgb_timing.pid").exists():
    p=subprocess.Popen([sys.executable,"-u","-c",code],cwd=h,stdout=(h/"lgb_timing.log").open("ab",buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
    (h/"lgb_timing.pid").write_text(str(p.pid))
print("Training-only GPU timing started.")
