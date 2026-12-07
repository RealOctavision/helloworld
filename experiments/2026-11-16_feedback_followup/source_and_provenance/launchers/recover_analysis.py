from pathlib import Path
import time,subprocess,sys,json
H=Path('/content/review53');O=H/'followup';start=time.monotonic()
if '--start' in sys.argv:
 p=subprocess.Popen([sys.executable,'-u',__file__],stdout=(H/'recovered_analysis.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
 print('ANALYSIS_PID',p.pid,flush=True);sys.exit(0)
while not (O/'tree_packet/result.json').exists():
 if time.monotonic()-start>3600:raise TimeoutError('tree not complete')
 time.sleep(5)
rows=[]
for phase in ['e01','e06','e07']:
 p=subprocess.run([sys.executable,'-u',str(H/'campaign.py'),phase],cwd=H,timeout=2400)
 rows.append(dict(phase=phase,returncode=p.returncode));(O/'recovered_analysis_status.json').write_text(json.dumps(rows,indent=2))
 if p.returncode:break
print('RECOVERED_ANALYSIS_DONE',flush=True)
