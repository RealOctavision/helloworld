"""Mirror only the experiment logs until its evaluated predictions are available."""
import time
from pathlib import Path
import subprocess
import sys
r=Path(__file__).resolve().parent
while True:
    x=subprocess.run([sys.executable,str(r/'colab_status.py')],capture_output=True,text=True)
    evaluation=r/'colab_evaluation.log'
    if x.returncode:
        print('Log retrieval needs retry',flush=True)
    if evaluation.is_file() and 'ALL_EVALUATED' in evaluation.read_text():
        break
    time.sleep(45)
