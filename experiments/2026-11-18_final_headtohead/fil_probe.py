from pathlib import Path
import inspect, numpy as np, lightgbm as lgb
import treelite
from cuml.fil import ForestInference
print("load",inspect.signature(ForestInference.load_from_treelite_model),"predict",inspect.signature(ForestInference.predict_proba),flush=True)
rng=np.random.default_rng(43);x=rng.normal(size=(4096,34)).astype("f4");y=np.argmax(x[:,:5],axis=1)
m=lgb.train(dict(objective="multiclass",num_class=5,verbosity=-1,num_threads=2),lgb.Dataset(x,label=y),num_boost_round=20)
t=treelite.frontend.from_lightgbm(m)
forest=ForestInference.load_from_treelite_model(t,is_classifier=True,output_type="numpy")
print("predict",inspect.signature(forest.predict),flush=True)
a=forest.predict_proba(x)
print("shape",a.shape,"error",np.abs(a-m.predict(x,num_threads=2)).max(),flush=True)
