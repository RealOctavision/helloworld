"""Launch a script with a shared PyTorch/XGBoost OpenMP runtime on macOS."""
import importlib.util,os,sys
from pathlib import Path
env=os.environ.copy()
if sys.platform=='darwin':
    spec=importlib.util.find_spec('torch')
    if spec is None:raise SystemExit('Install requirements.txt first')
    env['DYLD_LIBRARY_PATH']=str(Path(spec.origin).parent/'lib')
os.execve(sys.executable,[sys.executable,*sys.argv[1:]],env)
