from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90');assert not (r/'fresh_blend.pid').exists()
code="""from pathlib import Path
import subprocess,sys,json,time
r=Path('/content/target90')
while not (r/'blend_complete.json').exists():time.sleep(10)
for arm in ['no_ipt','with_ipt']:
 subprocess.run([sys.executable,'-u',str(r/'blend_stats.py'),str(r/'runs'/f'fresh_mlp_100000_{arm}_s815'),'--weights','.25'],cwd=r,check=True)
(r/'fresh_blend_complete.json').write_text(json.dumps({'complete':True,'test_accessed':False}))
"""
(r/'run_fresh_blends.py').write_text(code);log=(r/'fresh_blend.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(r/'run_fresh_blends.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'fresh_blend.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid}))
