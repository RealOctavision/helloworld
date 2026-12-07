"""Execute already-planned temporal arms while the independent tree jobs run."""
from pathlib import Path
import subprocess,sys,json,time
H=Path('/content/review53')
if '--start' in sys.argv:
    p=subprocess.Popen([sys.executable,'-u',__file__],cwd=H,stdout=(H/'parallel_temporal.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
    print('PARALLEL_TEMPORAL_PID',p.pid,flush=True)
else:
    rows=[]
    for kind in ['first30','whole']:
        start=time.monotonic()
        p=subprocess.run([sys.executable,'-u',str(H/'temporal.py'),'train','--kind',kind,'--arm','no_ipt'],cwd=H)
        rows.append(dict(kind=kind,arm='no_ipt',returncode=p.returncode,seconds=time.monotonic()-start))
        (H/'followup/parallel_temporal_status.json').write_text(json.dumps(rows,indent=2))
        if p.returncode:raise SystemExit(p.returncode)
    print('PARALLEL_TEMPORAL_DONE',flush=True)
