"""Retry only CLI initial-chdir connection failures, before requested code runs."""
from pathlib import Path
import subprocess,sys
r=Path(__file__).resolve().parent
for attempt in range(1,4):
 p=subprocess.run([sys.executable,str(r/'colab_call.py'),'exec','-s','capstone-target90-20261115','-f',sys.argv[1],'--timeout',sys.argv[2] if len(sys.argv)>2 else '90'],capture_output=True,text=True)
 output=p.stdout+p.stderr
 if p.returncode==0:
  print(p.stdout,end='');sys.exit(0)
 if 'RuntimeError: Connection was lost.' not in output or 'Ensure we are in /content' not in output:
  print(output[-2000:]);sys.exit(p.returncode)
 print(f'INITIAL_CONNECTION_RETRY {attempt}',flush=True)
print('Initial Colab connection failed after3 attempts; no requested code executed.');sys.exit(1)
