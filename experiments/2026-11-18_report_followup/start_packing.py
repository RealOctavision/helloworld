from pathlib import Path
import subprocess,sys
h=Path('/content/revision53')
p=subprocess.Popen([sys.executable,'-u',str(h/'pack_results.py')],stdout=(h/'packing.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
print('PACKING_QUEUED',p.pid)
