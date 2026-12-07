"""Run three fitting-independent local scoring workers once all 10 weights are frozen."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
LOCK=HERE.parent/"training_lock.json"
def call(seed):
    with (HERE/f"s{seed}.log").open("a") as f:
        subprocess.run([sys.executable,str(HERE/"score_inheritance.py"),"--seed",str(seed)],stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=="__main__":
    start=time.monotonic()
    while not LOCK.exists():
        if time.monotonic()-start>2520:raise TimeoutError("Combined 10-model lock has not appeared")
        time.sleep(8)
    with ThreadPoolExecutor(3) as e:list(e.map(call,range(201,211)))
    subprocess.run([sys.executable,str(HERE/"score_inheritance.py"),"--analyze"],check=True)
    subprocess.run([sys.executable,str(HERE/"report.py")],check=True)
    print("finished",flush=True)
