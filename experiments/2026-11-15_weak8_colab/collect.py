"""Recover each completed stage through the official CLI contents API."""
from pathlib import Path
import tarfile,hashlib,json,time,argparse
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent;state.auth_provider=AuthProvider.OAUTH2
p=argparse.ArgumentParser();p.add_argument('--stage2',action='store_true');p.add_argument('--extra',action='store_true');a=p.parse_args()
names=([f'experts_{arm}' for arm in ['no_ipt','with_ipt']]+[f'prototype{k}_{arm}' for k in [1,4] for arm in ['no_ipt','with_ipt']]) if a.stage2 else [f'{scope}_{arm}_d7_r400' for scope in ['stats','packet','hybrid'] for arm in ['no_ipt','with_ipt']]
if a.extra:names=[f'ratios_{arm}_d7_r400' for arm in ['no_ipt','with_ipt']]+[f'cat_{kind}_{arm}_d8_r600' for arm in ['no_ipt','with_ipt'] for kind in ['numeric','categorical']]
done=set();start=time.monotonic()
for name in names:
    receipt=H/(name+'.receipt.json');archive=H/(name+'.tar.xz')
    complete=(H/'specialists'/name.removeprefix('experts_')/'complete.json') if name.startswith('experts_') else H/'runs'/name/'complete.json'
    if receipt.exists() and archive.exists() and complete.exists():
        assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==json.loads(receipt.read_text())['sha256']
        done.add(name)
print('COLLECT_RESUME',sorted(done),flush=True)
while len(done)<len(names) and time.monotonic()-start<10800:
    try:
        c=ContentsClient(state.get_session('capstone-weak8-20261115'))
        available={p['name'] for p in c.list_dir('/content/weak8')['content']}
        for name in names:
            if name in done or name+'.tar.xz' not in available:continue
            dest=H/(name+'.tar.xz');c.download('/content/weak8/'+dest.name,str(dest))
            with tarfile.open(dest) as t:t.extractall(H if a.stage2 else H/'runs',filter='data')
            receipt=dict(bytes=dest.stat().st_size,sha256=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest())
            (H/(name+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n');done.add(name)
            complete=(H/'specialists'/name.removeprefix('experts_')/'complete.json') if name.startswith('experts_') else H/'runs'/name/'complete.json'
            score=json.loads(complete.read_text())['selected']['macro_f1']
            print('RECOVERED',name,round(100*score,4),receipt,flush=True)
    except Exception as e:
        print('COLLECT_RETRY',type(e).__name__,flush=True)
    if len(done)<len(names):time.sleep(35)
print('COLLECT_FINISHED',len(done),flush=True)
