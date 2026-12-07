"""Fresh public-initialized first30 candidates; matched data and update budget."""
from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
# Use the metadata-preparation gap for one fresh first30 run, then give flow
# experiments priority. The other fresh runs wait for the flow campaign.
while not (HERE/'stage1_complete.json').exists():time.sleep(20)
for readout in ['mlp','position']:
    for arm in ['no_ipt','with_ipt']:
        if (readout,arm)!=('mlp','no_ipt'):
            while not (HERE/'flow_complete.json').exists():time.sleep(20)
        name=f'fresh_{readout}_100000_{arm}_s815';run=HERE/'runs'/name
        if not (run/'complete.json').exists():
            args=[sys.executable,'-u',str(HERE/'train.py'),'--name',name,'--arm',arm,'--readout',readout,
                '--source','large','--cap','100000','--steps','48000','--seed','815','--batch','128',
                '--lr','.0005','--bn-mode','train','--device','cuda','--eval-every','8000','--threads','4']
            print('FRESH_LAUNCH',name,flush=True);subprocess.run(args,cwd=HERE,check=True)
        if not (HERE/'full_selection'/name/'selection.json').exists():
            subprocess.run([sys.executable,'-u',str(HERE/'calibrate_full.py'),str(run),'--device','cuda','--threads','2'],check=True)
        if not (HERE/'full_selection'/name/'length_selection.json').exists():
            subprocess.run([sys.executable,'-u',str(HERE/'fit_length_bias.py'),str(run)],check=True)
        if (readout,arm)==('mlp','no_ipt'):
            (HERE/'fresh_first_done.json').write_text(json.dumps(dict(completed=True,time=time.time()))+'\n')
(HERE/'fresh_complete.json').write_text(json.dumps(dict(completed=True,time=time.time()))+'\n')
