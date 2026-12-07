"""Run and verify the finite extension only after completion of priority KPI readouts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
NEW=HERE.parent/"factorized_control/new_seed_replication"
LOG=HERE/"logs"
LOG.mkdir(exist_ok=True)
def launch(script,*args):
    with (LOG/("_".join([script.split(".")[0],*(s.strip("-") for s in args)])+".log")).open("a") as f:
        subprocess.run([sys.executable,str(HERE/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
def fit(job):
    seed,arm=job
    if not (HERE/"runs"/f"{arm}_s{seed}"/"metrics.json").exists():
        launch("fit.py","--seed",str(seed),"--arm",arm)
def main():
    while not ((NEW/"readout/summary.csv").is_file() and (NEW/"long_control/readout/summary.csv").is_file()):
        time.sleep(15)
    seeds=range(206,211)
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(fit,[(s,a) for a in ("A_CE","A_oldKD","B_CE","B_oldKD") for s in seeds]))
    launch("readout.py","--lock")
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(lambda s:launch("readout.py","--seed",str(s)),seeds))
    launch("readout.py","--analyze")
if __name__=="__main__":main()
