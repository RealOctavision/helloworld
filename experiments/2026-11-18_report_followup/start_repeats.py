from pathlib import Path
import subprocess,sys,shutil
h=Path('/content/revision53')
assert (h/'temporal_matched.py').exists(),'Initial extraction not yet ready'
shutil.copy2('/content/temporal_matched_updated.py',h/'temporal_matched.py')
p=subprocess.Popen([sys.executable,'-u','/content/run_repeats.py'],stdout=(h/'repeats.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('REPEATS_PID',p.pid,flush=True)
