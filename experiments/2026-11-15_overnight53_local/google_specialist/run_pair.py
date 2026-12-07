"""Run the preregistered local specialist pair and freeze before follow-up test."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from core import sha, dump, DATA, HERE

def run(args):
    print('EXEC', ' '.join(map(str,args)), flush=True)
    subprocess.run([sys.executable, *map(str,args)], cwd=HERE, check=True)

def main():
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    awake = subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())])
    try:
        names=[]
        for arm in protocol['arms']:
            name=f'google25_mlp30k_{arm}_s815'; names.append(name)
            run(['train.py','--name',name,'--arm',arm,'--readout','mlp','--source','medium',
                 '--cap','30000','--steps',str(protocol['steps']),'--eval-every',str(protocol['eval_every']),
                 '--lr','0.0005','--bn-mode','train','--device','mps','--threads','4'])
        configs=[json.loads((HERE/'runs'/n/'protocol.json').read_text()) for n in names]
        completions=[json.loads((HERE/'runs'/n/'complete.json').read_text()) for n in names]
        keys=['train_indices_sha256','train_manifest_sha256','initial_state_sha256','parameters','steps','batch','lr','seed','device','bn_mode']
        for key in keys: assert configs[0][key]==configs[1][key],key
        assert completions[0]['batch_order_sha256']==completions[1]['batch_order_sha256']
        dump(HERE/'pair_verification.json',dict(runs=names,matching=keys+['complete.batch_order_sha256'],
             protocol_sha256=sha(HERE/'PROTOCOL.json')))
        candidates=[]
        for name in names:
            folder=HERE/'runs'/name
            run(['calibrate_full.py',folder,'--device','mps','--threads','2'])
            run(['fit_length_bias.py',folder])
            selected=HERE/'full_selection'/name
            bias=selected/'length_bias.json'
            candidates.append(dict(run=name,run_path=str(folder),checkpoint_sha256=sha(folder/'best.pt'),
                bias_file=str(bias),bias_sha256=sha(bias),data_manifest_sha256=sha(DATA/'manifest.json'),
                selection_macro_f1=json.loads((selected/'length_selection.json').read_text())['selected']['macro_f1']))
        freeze=HERE/'frozen_selection.json';assert not freeze.exists()
        dump(freeze,dict(created_utc=datetime.now(timezone.utc).isoformat(),candidates=candidates,
            purpose='Post-hoc requested Google-only follow-up on existing test; not a new blind test',
            protocol_sha256=sha(HERE/'PROTOCOL.json')))
        for rec in candidates:
            run(['evaluate.py',rec['run_path'],'--split','test','--device','mps','--threads','2',
                 '--bias-file',rec['bias_file'],'--freeze',freeze])
        dump(HERE/'complete.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
            frozen_selection_sha256=sha(freeze),runs=names))
        print('GOOGLE_SPECIALISTS_COMPLETE',flush=True)
    finally:
        if awake.poll() is None: awake.terminate()

if __name__=='__main__':main()
