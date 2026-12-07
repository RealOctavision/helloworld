from pathlib import Path
import subprocess,sys,time,os
h=Path('/content/revision53');start=time.monotonic()
while 'MATCHED_CAMPAIGN_DONE' not in (h/'campaign.log').read_text(errors='replace'):
 if time.monotonic()-start>5*3600:raise TimeoutError('Initial paired campaign unfinished')
 time.sleep(15)
for seed in [9512,9513]:
 env={**os.environ,'REVISION_SEED':str(seed)}
 for arm in ['past','mixed']:
  for kind in ['first30','whole']:
   print('REPEAT_START',seed,arm,kind,flush=True)
   subprocess.run([sys.executable,'-u',str(h/'temporal_matched.py'),'train','--arm',arm,'--kind',kind],env=env,cwd=h,check=True)
print('MATCHED_REPEATS_DONE',flush=True)
