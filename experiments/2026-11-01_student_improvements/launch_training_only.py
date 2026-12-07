# STUDENT_INTERVENTIONS_TRAIN_ONLY_FOREGROUND_ONCE
from pathlib import Path
import os,sys,json,hashlib,zipfile,subprocess,time
root=Path('/content/student_improvements_20261101')
assert not root.exists(), 'Refuse duplicate campaign'
root.mkdir()
p=root/'training_bundle_final.zip'
with p.open('wb')as f:
 for i in range(6):f.write(Path('/content/improvement_eval_part_'+str(i)+'.bin').read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()=='94740453a9f0c00bb76b48e60f243c80fbbf3597db5002ed6992d6a1245bca15'
with zipfile.ZipFile(p)as z:
 assert z.testzip() is None
 assert all(not Path(n).is_absolute()and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(root)
for f,h in json.loads((root/'input_hashes.json').read_text()).items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
print('ALL_INPUT_HASHES_VERIFIED',flush=True)
env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
with (root/'campaign.log').open('w')as log:
 proc=subprocess.Popen([sys.executable,'-u',str(root/'campaign.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env)
 print('STARTED_CUDA_FITS',proc.pid,flush=True)
 last=None
 while proc.poll() is None:
  path=root/'results/status.json'
  if path.exists():
   s=json.loads(path.read_text())
   if s!=last:print('PROGRESS',json.dumps(s),flush=True);last=s
  time.sleep(15)
 print('EXIT',proc.returncode,flush=True)
 print('FINAL_STATUS',(root/'results/status.json').read_text()if(root/'results/status.json').exists()else'missing',flush=True)
 if proc.returncode!=0:print((root/'campaign.log').read_text()[-12000:],flush=True)
arc=root/'archives';arc.mkdir(exist_ok=True)
with zipfile.ZipFile(arc/'final_operations.zip','w',zipfile.ZIP_DEFLATED)as z:
 for f in ['protocol.json','execution_addendum.json','input_hashes.json','student_variants.py','campaign.py','campaign.log','results/status.json','results/environment.json','results/nvidia-smi.txt','results/pip-freeze.txt']:
  if(root/f).exists():z.write(root/f,f)
index={q.name:dict(bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest())for q in sorted(arc.glob('*.zip'))}
print('FINAL_RECOVERY_INDEX',json.dumps(index),flush=True)
