from pathlib import Path
import subprocess,sys,time,json,tarfile,hashlib,shutil
H=Path('/content/review53');O=H/'followup';O.mkdir(exist_ok=True)
start=time.monotonic();deadline=start+3*3600
for name in ['campaign.py','original_candidate_metrics.json','public_checkpoint.pth']:
    shutil.copy2(Path('/content')/name,H/name)
def write_status(rows):
    p=O/'campaign_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(tasks=rows,elapsed=time.monotonic()-start),indent=2));q.replace(p)
    tmp=H/'followup_results.partial'
    with tarfile.open(tmp,'w:gz') as t:
        for p in O.rglob('*'):
            if p.suffix in ['.json','.csv','.md'] and p.is_file():t.add(p,arcname=str(p.relative_to(O)))
    tmp.replace(H/'followup_results.tar.gz')
rows=[]
while not (H/'data/ready.json').exists():
    if time.monotonic()-start>3600:raise TimeoutError('data preparation not complete')
    time.sleep(10)
print('CAMPAIGN_READY',flush=True)
tasks=[['campaign.py','e01'],['campaign.py','e06'],['campaign.py','e07'],
       ['campaign.py','tree','--kind','packet'],['temporal.py','prepare'],
       ['temporal.py','train','--kind','first30','--arm','with_ipt'],
       ['temporal.py','train','--kind','whole','--arm','with_ipt']]
for seed in [9311,9312,9313]:
    for kind in ['baseline','capacity','joint']:tasks.append(['campaign.py','paired','--kind',kind,'--seed',str(seed)])
tasks.extend([['campaign.py','tree','--kind','raw'],['campaign.py','tree','--kind','stats'],
              ['temporal.py','train','--kind','first30','--arm','no_ipt'],
              ['temporal.py','train','--kind','whole','--arm','no_ipt']])
for args in tasks:
    remain=deadline-time.monotonic()
    if remain<120:rows.append(dict(args=args,status='not_started_budget'));write_status(rows);continue
    if args[1] in ['e06','e07'] and not (O/'e01.json').exists():
        rows.append(dict(args=args,status='not_started_failed_parity_or_e01'));write_status(rows);continue
    print('START_TASK',args,flush=True);t0=time.monotonic()
    p=subprocess.Popen([sys.executable,'-u',*args],cwd=H)
    try:rc=p.wait(timeout=remain);status='complete' if rc==0 else 'failed'
    except subprocess.TimeoutExpired:p.terminate();p.wait();rc=-1;status='timeout'
    rows.append(dict(args=args,status=status,returncode=rc,seconds=time.monotonic()-t0));write_status(rows)
    print('END_TASK',args,status,flush=True)
print('FOLLOWUP_CAMPAIGN_DONE',flush=True)
