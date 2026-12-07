from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90');assert not (r/'stats_tree.pid').exists()
code="""from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90')
for arm in ['no_ipt','with_ipt']:
 subprocess.run([sys.executable,'-u',str(r/'train_stats_tree.py'),'--arm',arm],cwd=r,check=True)
(r/'stats_tree_complete.json').write_text(json.dumps({'complete':True,'test_accessed':False}))
"""
(r/'run_stats_trees.py').write_text(code);log=(r/'stats_tree.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(r/'run_stats_trees.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'stats_tree.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid}))
