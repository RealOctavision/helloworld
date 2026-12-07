"""Read out one fixed control after all five training snapshots are available."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
def eval_seed(seed):
    with (HERE/f"seed{seed}.log").open("a") as out:
        subprocess.run([sys.executable,str(HERE/"assess.py"),"--seed",str(seed)],stdout=out,stderr=subprocess.STDOUT,check=True)
if __name__=="__main__":
    marker=HERE.parent/"training_lock.json"
    while not marker.is_file():time.sleep(15)
    with ThreadPoolExecutor(2) as workers:list(workers.map(eval_seed,range(206,211)))
    subprocess.run([sys.executable,str(HERE/"assess.py"),"--analyze"],check=True)
    subprocess.run([sys.executable,str(HERE/"report.py")],check=True)
