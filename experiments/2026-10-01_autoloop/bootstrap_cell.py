# Run this cell in the authorized A100 Colab notebook.
import sys, subprocess, pathlib, json, hashlib, zipfile
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'cesnet-models==0.4.1', 'tables', 'lightgbm'])
import torch
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
print('GPU:', torch.cuda.get_device_name(0), flush=True)
loop_root = pathlib.Path('/content/quic_autoloop_20261001')
loop_root.mkdir(exist_ok=True)
print('READY_FOR_RESEARCH_BUNDLE', str(loop_root), flush=True)
