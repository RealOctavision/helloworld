from pathlib import Path
import os,signal,subprocess,sys
H=Path('/content/review53');pid=15008
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
assert '/content/data_budget.py' in cmd and '--run-now' not in cmd
assert 'DATA_BUDGET_TRAIN' not in (H/'data_budget.log').read_text()
os.kill(pid,signal.SIGTERM)
subprocess.run([sys.executable,'/content/data_budget.py','--start','--run-now'],check=True)
