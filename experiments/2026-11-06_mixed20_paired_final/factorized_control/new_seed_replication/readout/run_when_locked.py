"""Wait only for committed artifacts, fail visibly, and resume a previously incomplete readout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
NEW=HERE.parent

def wait_for(path):
    # Local finite-job watcher. No external service or recurring scheduler.
    while not path.is_file():
        time.sleep(15)


def command(script,*args):
    logfile=HERE/("log_"+"_".join((Path(script).stem,*[value.strip("-") for value in args]))+".txt")
    with logfile.open("a") as f:
        subprocess.run([sys.executable,str(HERE/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)


def bridge():
    wait_for(NEW/"teachers/s201/locked.json")
    if not (HERE/"bridge201/scores.csv").is_file():
        command("bridge201.py")


def series():
    wait_for(NEW/"lock.json")
    command("read_new.py","--prepare")
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(lambda s:command("read_new.py","--seed",str(s)),range(206,211)))
    command("read_new.py","--summarize")


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as ex:
        jobs=[ex.submit(bridge),ex.submit(series)]
        for job in jobs: job.result()
