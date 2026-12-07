"""Read job logs through Colab CLI file transfer, avoiding flaky WebSocket polls."""
from pathlib import Path
import subprocess,sys,json,argparse
HERE=Path(__file__).resolve().parent;cursorfile=HERE/'log_cursors.json'
cursors=json.loads(cursorfile.read_text()) if cursorfile.exists() else {}
p=argparse.ArgumentParser();p.add_argument('--names',nargs='+',default=['recovery']);args=p.parse_args()
for name in args.names:
    dest=HERE/f'remote_{name}.log'
    r=subprocess.run([sys.executable,str(HERE/'colab_call.py'),'download','-s','capstone-target90-20261115',
        f'/content/target90/{name}.log',str(dest)],capture_output=True,text=True,timeout=60)
    if r.returncode:print('LOG_DOWNLOAD_ERROR',name,(r.stdout+r.stderr)[-300:],flush=True);continue
    lines=dest.read_text().splitlines();start=cursors.get(name,0)
    if start>len(lines):start=0
    new=lines[start:];important=[s for s in new if s.startswith(('RECOVERY_','CACHE_RESTORED','VALID','DONE','FLOW_LAUNCH','FRESH_LAUNCH','FULL_SELECTED','LENGTH_BIAS','STATS_VALID','STATS_DONE','TREE_VALID','TREE_DONE','STATSTREE_VALID','STATSTREE_DONE','GATES_DONE','Traceback','AssertionError','RuntimeError','TypeError','ValueError'))]
    print(name.upper(),'\n'+'\n'.join(dict.fromkeys(important[-10:]+new[-2:])),flush=True)
    cursors[name]=len(lines)
cursorfile.write_text(json.dumps(cursors)+'\n')
