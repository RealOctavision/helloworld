# Authorized numerical repair resume; original deadlines and six fits unchanged.
from pathlib import Path
import subprocess,sys,json
r=Path('/content/q1_teacher_kd_20261102')
assert json.loads((r/'supervisor_status.json').read_text())['state']=='failed'
assert (r/'numerical_repair.json').exists()
with subprocess.Popen([sys.executable,'-u',str(r/'launch_q1.py'),'--resume'],cwd=r,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
    for line in p.stdout:
        print(line,end='',flush=True)
    code=p.wait()
print('SUPERVISOR_PROCESS_EXIT',code,flush=True)
