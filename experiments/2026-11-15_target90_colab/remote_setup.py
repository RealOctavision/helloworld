import importlib.metadata, subprocess, sys, json, platform
try: version = importlib.metadata.version('cesnet-models')
except importlib.metadata.PackageNotFoundError: version = None
if version != '0.4.1':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'cesnet-models==0.4.1'], check=True)
import torch, numpy as np
assert torch.cuda.is_available()
print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
    cuda=torch.version.cuda, numpy=np.__version__, device=torch.cuda.get_device_name(),
    gpu_memory=torch.cuda.get_device_properties(0).total_memory)))
