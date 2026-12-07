"""Sequence all reads after training; keep one CPU worker active at a time."""
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
for seed in range(206,211):
    for arm in ('B_strictKD','B_strictInKD'):
        while not (here/'runs'/f'{arm}_s{seed}'/'metrics.json').exists():
            time.sleep(5)
for stage in ('lock','infer','summarize'):
    subprocess.run([sys.executable,str(here/'evaluate.py'),stage],check=True)
