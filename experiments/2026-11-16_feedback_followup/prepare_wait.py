from pathlib import Path
import subprocess,time,sys
h=Path('/content/review53');start=time.monotonic()
while not all((h/(n+'.h5')).exists() for n in ['M','XS']):
 if time.monotonic()-start>5400:raise TimeoutError('download not complete')
 time.sleep(10)
p=subprocess.run([sys.executable,'-u',str(h/'prepare.py')],cwd=h)
assert p.returncode==0
print('PREPARATION_DONE',flush=True)
