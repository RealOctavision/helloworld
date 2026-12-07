from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
base = here.parent
exp = base.parent
folder = Path(sys.argv[1])
archive = folder/'flow_bias_code.zip'
sources = {
    'run.py':here/'run.py', 'protocol.json':here/'protocol.json',
    'original_train.py':base/'train.py',
    'cnn_comparison.py':exp/'2026-11-14_main/mixed_month_cnn/sources/cnn_comparison.py',
    'public.pth':exp/'2026-11-14_main/mixed_month_cnn/bundle/public_checkpoint.pth',
    'core.py':exp/'2026-11-15_target90_colab/core.py',
    'flow_core.py':exp/'2026-11-15_target90_colab/flow_core.py'}
for name in json.loads((here/'protocol.json').read_text())['cohorts']:
    for suffix in ('.pt','_prediction.npy'):
        sources[name+suffix] = base/'results'/(name+suffix)
with ZipFile(archive,'w',ZIP_DEFLATED) as z:
    for name,path in sources.items():
        z.write(path,name)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
print(digest,archive.stat().st_size)
