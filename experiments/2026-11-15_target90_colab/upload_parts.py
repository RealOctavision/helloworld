"""Use the requested CLI, bounded files, and redact signed runtime URLs on errors."""
from pathlib import Path
import subprocess,sys,re,time,argparse,concurrent.futures
HERE=Path(__file__).resolve().parent
CLI=HERE.parents[1]/'.tools/colab-cli/bin/colab'
p=argparse.ArgumentParser();p.add_argument('--bundle',default='training_bundle.tar.gz');p.add_argument('--prefix',default='target90');p.add_argument('--workers',type=int,default=1);args=p.parse_args();assert 1<=args.workers<=3
parts=HERE/f'{args.prefix}_upload_parts';parts.mkdir(exist_ok=True)
with (HERE/args.bundle).open('rb') as f:
    i=0
    while data:=f.read(16*1024*1024):
        p=parts/f'part_{i:03d}';p.write_bytes(data);i+=1
def upload(p):
    if p.suffix=='.uploaded' or p.with_suffix('.uploaded').exists():return
    for attempt in range(3):
        r=subprocess.run([str(CLI),'upload','-s','capstone-target90-20261115',str(p),'/content/'+args.prefix+'_'+p.name],text=True,capture_output=True)
        if r.returncode==0:
            p.with_suffix('.uploaded').write_text('ok\n');print('UPLOADED',p.name,flush=True);break
        print('RETRY',p.name,attempt+1,re.sub(r'https?://\S+','[runtime URL redacted]',r.stdout+r.stderr)[-500:],flush=True)
        time.sleep(2)
    else:raise RuntimeError('Failed upload '+p.name)
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    list(pool.map(upload,sorted(parts.iterdir())))
print('ALL_UPLOADED',i,flush=True)
