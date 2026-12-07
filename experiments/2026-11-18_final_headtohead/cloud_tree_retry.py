from pathlib import Path
import subprocess,sys
h=Path("/content");marker=h/"tree_dp.pid"
if not marker.exists():
    p=subprocess.Popen([sys.executable,"-u","tree.py"],cwd=h,stdout=(h/"treefit.log").open("ab",buffering=0),
       stderr=subprocess.STDOUT,start_new_session=True)
    marker.write_text(str(p.pid))
print("Full-pool LightGBM retry started.")
