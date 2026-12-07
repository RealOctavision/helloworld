"""Full-calibration/selection review of specified completed local candidates."""
import argparse,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--threads',default='2');p.add_argument('--device',default='cpu');a=p.parse_args()
deadline=time.monotonic()+18000
for name in a.runs:
    run=HERE/'runs'/name;out=HERE/'full_selection'/name
    while not (run/'complete.json').exists():
        if time.monotonic()>deadline:raise TimeoutError(name)
        time.sleep(5)
    print('REVIEW_START',name,flush=True)
    if not (out/'selection.json').exists():
        subprocess.run([sys.executable,str(HERE/'calibrate_full.py'),str(run),'--threads',a.threads,'--device',a.device],check=True)
    if not (out/'length_selection.json').exists():
        subprocess.run([sys.executable,str(HERE/'fit_length_bias.py'),str(run)],check=True)
    selected=json.loads((out/'selection.json').read_text())['selected']
    length=json.loads((out/'length_selection.json').read_text())['selected']
    print('REVIEW_DONE',name,'class_bias',selected['macro_f1']*100,'length_bias',length['macro_f1']*100,flush=True)
