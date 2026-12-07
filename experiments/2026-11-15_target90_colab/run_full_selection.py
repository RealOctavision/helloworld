"""Apply the unchanged full calibration procedure to every completed control."""
from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
expected=[f'continue_{readout}_{cap}_{arm}_s1815' for cap in [30000,100000]
    for readout in ['mlp','ordered_residual'] for arm in ['no_ipt','with_ipt']]
for name in expected:
    run=HERE/'runs'/name
    while not (run/'complete.json').exists():time.sleep(15)
    if not (HERE/'full_selection'/name/'selection.json').exists():
        subprocess.run([sys.executable,'-u',str(HERE/'calibrate_full.py'),str(run),'--device','cuda','--threads','2'],check=True)
    if not (HERE/'full_selection'/name/'length_selection.json').exists():
        subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(run)],check=True)
(HERE/'full_selection_complete.json').write_text(json.dumps(dict(completed=True,time=time.time()))+'\n')
