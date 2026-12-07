"""Run pending fixed arms locally while teachers finish immutable target caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import subprocess
import sys
import time

from fit import ARMS, HERE, target_file


def run(seed,arm):
    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    with (logs / f"{arm}_s{seed}.log").open("a") as log:
        result = subprocess.run([sys.executable,"-u",str(HERE/"fit.py"),"--seed",str(seed),"--arm",arm],
                                stdout=log,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        raise RuntimeError(f"Fit failed (see logs): {arm} s{seed}: {result.returncode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    opts=parser.parse_args()
    pending=[(s,a) for a in ARMS for s in range(201,206)
             if not (HERE/"runs"/f"{a}_s{s}"/"metrics.json").exists()]
    active={}
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        while pending or active:
            for s,a in list(pending):
                if len(active)==opts.workers:
                    break
                target=target_file(a,s)
                if target and not target.is_file():
                    continue
                job=pool.submit(run,s,a)
                active[job]=(s,a)
                pending.remove((s,a))
                print("start",s,a,flush=True)
            if active:
                done,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                for job in done:
                    s,a=active.pop(job)
                    job.result()
                    print("complete",s,a,flush=True)
            elif pending:
                time.sleep(5)
    print("all requested fits completed",flush=True)


if __name__=="__main__":
    main()
