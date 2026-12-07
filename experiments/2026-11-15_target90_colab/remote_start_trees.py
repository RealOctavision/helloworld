from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90');sys.path.insert(0,str(r));assert not (r/'tree.pid').exists()
from residual_tree import *
setup(2);xx=np.ones((100,3,30),dtype='f4');ss=np.ones((100,37),dtype='f4');z=np.zeros((100,53),'f4')
f=tree_features(xx,ss,z,'no_ipt','whole_flow');xx[:,0]*=500;ss[:,20:]*=900
assert np.array_equal(f,tree_features(xx,ss,z,'no_ipt','whole_flow'))
q=xgb.QuantileDMatrix(f,label=np.arange(100)%53,max_bin=128,nthread=2)
b=xgb.train({'device':'cuda','tree_method':'hist','objective':'multi:softprob','num_class':53,'max_depth':2,'max_bin':128,'nthread':2},q,num_boost_round=1)
assert b.predict(q).shape==(100,53)
code="""from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90')
for arm in ['no_ipt','with_ipt']:
 for scope in ['whole_flow','first30']:
  subprocess.run([sys.executable,'-u',str(r/'train_residual_tree.py'),'--arm',arm,'--scope',scope],cwd=r,check=True)
(r/'tree_complete.json').write_text(json.dumps({'complete':True,'test_accessed':False}))
"""
(r/'run_trees.py').write_text(code);log=(r/'tree.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(r/'run_trees.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'tree.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid,'smoke':'CUDA53class pass; noIPT timing invariance pass'}))
