from pathlib import Path
import subprocess,sys
h=Path("/content")
m=h/"restore_retry.pid"
if not m.exists():
    p=subprocess.Popen([sys.executable,"-u","cloud_rows.py","--reuse"],cwd=h,
       stdout=(h/"restore.log").open("ab",buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
    m.write_text(str(p.pid))
print("Exact class-wise recovery running.")
