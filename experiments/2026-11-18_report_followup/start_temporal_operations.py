from pathlib import Path
import subprocess,sys
H=Path('/content/revision53')
p=subprocess.Popen([sys.executable,'-u',str(H/'temporal_operations.py')],stdout=(H/'temporal_operations.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
print('STARTED_TEMPORAL_OPERATIONS',p.pid)
