"""Run the additional reference methods; each GPU job runs to completion."""
import subprocess,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
def run(p,args):
    with (here/f"{p}_additional.log").open("a") as f:
        subprocess.run([sys.executable,"-u",str(here/"benchmark.py"),p,*args],stdout=f,stderr=subprocess.STDOUT,check=True)
# Start TLS primary models when the inputs are ready. Balance both protocols on the local GPU.
while not (here/"tls/split.json").exists():time.sleep(5)
run("tls",["--kinds","v1_warm","v2_warm","joint","author_ft","position","position_notime","joint_notime","v1","v2","pooled"])
run("quic",["--kinds","v2_warm","author_ft"])
for p,ks in [("quic",["v2_warm","v2","joint","author_ft"]),("tls",["v2_warm","v1_warm","joint","author_ft"])]:
    run(p,["--seeds","811","--steps","3072","--kinds",*ks])
