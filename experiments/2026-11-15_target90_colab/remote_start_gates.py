from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90');assert not (r/'gates.pid').exists()
code="""from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90')
for arm in ['no_ipt','with_ipt']:
 subprocess.run([sys.executable,'-u',str(r/'fit_expert_gates.py'),'--arm',arm],cwd=r,check=True)
(r/'gates_complete.json').write_text(json.dumps({'complete':True,'test_accessed':False}))
"""
(r/'run_gates.py').write_text(code);log=(r/'gates.log').open('w');p=subprocess.Popen([sys.executable,'-u',str(r/'run_gates.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'gates.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid}))
