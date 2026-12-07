import subprocess,sys,importlib.metadata,json
subprocess.run([sys.executable,'-m','pip','install','--quiet','cesnet-models==0.4.1'],check=True)
import torch,numpy,xgboost
assert torch.__version__=='2.14.1+cu130',torch.__version__
assert numpy.__version__=='2.4.6',numpy.__version__
assert xgboost.__version__=='3.4.1',xgboost.__version__
print(json.dumps({'python':sys.version,'torch':torch.__version__,'numpy':numpy.__version__,'xgboost':xgboost.__version__,'cesnet_models':importlib.metadata.version('cesnet-models'),'gpu':torch.cuda.get_device_name(),'incarnation':2}))
