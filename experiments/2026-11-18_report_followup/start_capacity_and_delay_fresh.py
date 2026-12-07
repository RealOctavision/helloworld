from pathlib import Path
import os,signal,subprocess,sys,time
H=Path('/content/revision53')
assert not (H/'fresh_results/frozen_before_prediction.json').exists(),'Fresh evaluation already started'
assert not (H/'exports/complete.json').exists()
for pid,expected in [(10786,'evaluate_fresh.py'),(14260,'pack_results.py')]:
    path=Path('/proc')/str(pid)/'cmdline'
    if path.exists():
        assert expected.encode() in path.read_bytes(),'Unexpected process; not stopped'
        os.kill(pid,signal.SIGTERM)
        for _ in range(50):
            if not path.exists():break
            time.sleep(.1)
for script,log in [('run_capacity.py','capacity.log'),('evaluate_fresh.py','fresh_evaluate.log'),('evaluate_capacity_fresh.py','capacity_fresh.log'),('pack_results.py','packing.log')]:
    p=subprocess.Popen([sys.executable,'-u',str(H/script)],stdout=(H/log).open('a'),stderr=subprocess.STDOUT,start_new_session=True);print('QUEUED',script,p.pid)
