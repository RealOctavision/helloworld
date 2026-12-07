# STUDENT_INTERVENTIONS_FOREGROUND_ONCE: no old campaign is touched.
from pathlib import Path
import os,sys,json,hashlib,zipfile,subprocess,time
root=Path('/content/student_improvements_20261101')
assert not root.exists(), 'Refuse duplicate campaign'
root.mkdir()
p=root/'input_bundle.zip'
with p.open('wb') as out:
 for i in range(6):out.write(Path('/content/improvement_part_'+str(i)+'.bin').read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()=='51685634bd4a1cd9449185aba455ca06e5e1a5bb84dc96b92a723cd295445c1c'
with zipfile.ZipFile(p)as z:
 assert z.testzip() is None
 assert all(not Path(n).is_absolute() and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(root)
p=root/'evaluation_bundle.zip'
with p.open('wb') as out:
 for i in range(122):out.write(Path('/content/improvement_eval_part_'+str(i)+'.bin').read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()=='1fbdde70aad52cd26bbe28750dd2f29bc2b513cd20a239d80fd22e98628f673d'
with zipfile.ZipFile(p)as z:
 assert z.testzip() is None
 assert all(not Path(n).is_absolute() and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(root)
p=Path('/content/improvement_eval_part_122.bin')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='bd867b6bb974d1bad1321fd0286859bead85c68ad5a7ab2b913ff99f4955d967'
with zipfile.ZipFile(p)as z:
 assert z.testzip() is None
 assert all(not Path(n).is_absolute() and '..'not in Path(n).parts for n in z.namelist())
 z.extractall(root)
for name in ['input_hashes.json','evaluation_hashes.json']:
 for f,h in json.loads((root/name).read_text()).items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
print('ALL_INPUT_HASHES_VERIFIED',flush=True)
env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for script,status,logname in [('campaign.py','results/status.json','campaign.log'),('remote_evaluate.py','evaluation/status.json','evaluation.log')]:
 if script=='remote_evaluate.py' and json.loads((root/'results/status.json').read_text())['state']!='completed':break
 with (root/logname).open('w')as log:
  proc=subprocess.Popen([sys.executable,'-u',str(root/script)],cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env)
  print('STARTED',script,proc.pid,flush=True)
  last=None
  while proc.poll() is None:
   path=root/status
   if path.exists():
    s=json.loads(path.read_text())
    if s!=last:print('PROGRESS',script,json.dumps(s),flush=True);last=s
   time.sleep(15)
  print('EXIT',script,proc.returncode,flush=True)
  print('STATUS',(root/status).read_text() if (root/status).exists() else 'missing',flush=True)
  if proc.returncode!=0:
   print((root/logname).read_text()[-12000:],flush=True);break
arc=root/'archives';arc.mkdir(exist_ok=True)
with zipfile.ZipFile(arc/'final_operations.zip','w',zipfile.ZIP_DEFLATED)as z:
 for f in ['protocol.json','execution_addendum.json','input_hashes.json','evaluation_hashes.json','student_variants.py','campaign.py','remote_evaluate.py','campaign.log','evaluation.log','results/status.json','results/environment.json','results/nvidia-smi.txt','results/pip-freeze.txt','evaluation/status.json']:
  if (root/f).exists():z.write(root/f,f)
index={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())for p in sorted(arc.glob('*.zip'))}
print('FINAL_RECOVERY_INDEX',json.dumps(index),flush=True)
