from pathlib import Path
import subprocess,sys,json,importlib.metadata
r=Path('/content/target90');assert not (r/'blend.pid').exists()
code="""from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90')
for arm in ['no_ipt','with_ipt']:
 subprocess.run([sys.executable,'-u',str(r/'blend_stats.py'),str(r/'runs'/f'continue_mlp_30000_{arm}_s1815')],cwd=r,check=True)
(r/'blend_complete.json').write_text(json.dumps({'complete':True,'test_accessed':False}))
"""
(r/'run_blends.py').write_text(code);log=(r/'blend.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(r/'run_blends.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'blend.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))
for n in ['xgboost','catboost','lightgbm']:
 try:print(n,importlib.metadata.version(n))
 except importlib.metadata.PackageNotFoundError:print(n,'absent')
