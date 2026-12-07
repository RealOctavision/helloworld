from pathlib import Path
import subprocess,sys
h=Path("/content")
if not (h/"tree_eval.pid").exists():
    code="""from pathlib import Path
import subprocess,sys,time,shutil,hashlib,json
h=Path('/content')
while not (h/'lgb/fit.json').exists():time.sleep(10)
subprocess.run([sys.executable,'-u','evaluate.py','lgb'],check=True)
for src,dest in [('round240.txt','tree_model.txt'),('fit.json','tree_fit.json'),('frozen.json','tree_frozen.json'),('result.json','tree_result.json'),('test_predictions.npy','tree_predictions.npy')]:
 shutil.copyfile(h/'lgb'/src,h/dest)
names=['tree_fit.json','tree_frozen.json','tree_result.json','tree_predictions.npy','tree_model.txt']
(h/'tree_exports.json').write_text(json.dumps({n:hashlib.sha256((h/n).read_bytes()).hexdigest() for n in names}))
"""
    p=subprocess.Popen([sys.executable,"-u","-c",code],cwd=h,stdout=(h/"tree_eval.log").open("ab",buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
    (h/"tree_eval.pid").write_text(str(p.pid))
print("tree evaluation queued")
