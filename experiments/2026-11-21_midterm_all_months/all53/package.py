from pathlib import Path
import hashlib
import sys
from zipfile import ZIP_DEFLATED, ZipFile

here=Path(__file__).resolve().parent
base=here.parent
exp=base.parent
sources={
    'run.py':here/'run.py','protocol.json':here/'protocol.json',
    'flow_experiment.py':base/'flow_calibration/run.py','original_train.py':base/'train.py',
    'cnn_comparison.py':exp/'2026-11-14_main/mixed_month_cnn/sources/cnn_comparison.py',
    'public.pth':exp/'2026-11-14_main/mixed_month_cnn/bundle/public_checkpoint.pth',
    'core.py':exp/'2026-11-15_target90_colab/core.py','flow_core.py':exp/'2026-11-15_target90_colab/flow_core.py',
}
# Use the existing flow_calibration launcher on this isolated VM.
archive=Path(sys.argv[1])/'flow_bias_code.zip'
with ZipFile(archive,'w',ZIP_DEFLATED) as z:
    for name,path in sources.items():
        z.write(path,name)
print(hashlib.sha256(archive.read_bytes()).hexdigest(),archive.stat().st_size)
