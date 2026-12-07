from pathlib import Path
import json,subprocess,sys,time,hashlib
H=Path('/content/revision53');start=time.monotonic()
while 'MATCHED_REPEATS_DONE' not in (H/'repeats.log').read_text(errors='replace'):
    if time.monotonic()-start>5*3600:raise TimeoutError('R08 waits exceeded five hours')
    time.sleep(15)
for seed in [9511,9512,9513]:subprocess.run([sys.executable,'-u',str(H/'capacity_repeat.py'),'--seed',str(seed)],cwd=H,check=True)
files={}
for seed in [9511,9512,9513]:
    joint=H/'matched'/('results' if seed==9511 else f'results_s{seed}')/'mixed/whole';control=H/'capacity'/str(seed)
    for folder,names in [(joint,['model.pt','tree.ubj','frozen.json']),(control,['model.pt','frozen.json','protocol.json'])]:
        for name in names:
            p=folder/name
            with p.open('rb') as f:files[str(p.relative_to(H))]=hashlib.file_digest(f,'sha256').hexdigest()
assert not (H/'fresh_results/complete.json').exists(),'Fresh results opened before all R08 models froze'
(H/'capacity/ready.json').write_text(json.dumps(dict(seeds=[9511,9512,9513],files_sha256=files,frozen_before_fresh_predictions=True,source='R05 independent first-stage fine-tuning then paired same-capacity continuation'),indent=2)+'\n');print('CAPACITY_TRAINING_DONE',flush=True)
