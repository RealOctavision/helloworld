from pathlib import Path
import subprocess,sys
h=Path("/content")
def start(name,script):
    marker=h/(name+".pid")
    if marker.exists():return
    p=subprocess.Popen([sys.executable,"-u","-c",script],cwd=h,stdout=(h/(name+".log")).open("ab",buffering=0),
                        stderr=subprocess.STDOUT,start_new_session=True)
    marker.write_text(str(p.pid))
start("restore","from pathlib import Path; import time,runpy\nwhile not Path('ORIG.h5').exists():time.sleep(10)\nrunpy.run_path('cloud_rows.py',run_name='__main__')")
start("treefit","from pathlib import Path; import time,runpy\nwhile not Path('cloud_ready.json').exists():time.sleep(10)\nrunpy.run_path('tree.py',run_name='__main__')")
print("Restoration and tree fit are queued.")
