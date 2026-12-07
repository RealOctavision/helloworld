"""Recover declared extended-data experiments as each atomic archive arrives."""
from pathlib import Path
import json,hashlib,tarfile,time,argparse
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent;state.auth_provider=AuthProvider.OAUTH2
names=[f'{prefix}_{arm}.tar.gz' for prefix in ['expanded_control','expanded_data'] for arm in ['with_ipt','no_ipt']]+[f'stats_{arm}_d7_r400_augmented.tar.gz' for arm in ['with_ipt','no_ipt']]+['expanded_metadata.tar.gz']
p=argparse.ArgumentParser();p.add_argument('--visible',action='store_true');p.add_argument('--context',action='store_true');p.add_argument('--events',action='store_true');a=p.parse_args()
if a.visible:names=[f'visible_{arm}_d7_r400_augmented.tar.xz' for arm in ['with_ipt','no_ipt']]+['visible_metadata.tar.gz']
if a.context:names=[f'context_{scope}_{arm}.tar.gz' for scope in ['stats','visible'] for arm in ['with_ipt','no_ipt']]+['context_metadata.tar.gz']
if a.events:names=['events_experiments.tar.gz']
done=set();start=time.monotonic()
for name in names:
    p=H/name;r=H/(name+'.receipt.json')
    if p.exists() and r.exists() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==json.loads(r.read_text())['sha256']:done.add(name)
while len(done)<len(names) and time.monotonic()-start<21600:
    try:
        c=ContentsClient(state.get_session('capstone-weak8-20261115'));available={v['name'] for v in c.list_dir('/content/weak8')['content']}
        for name in names:
            if name in done or name not in available:continue
            p=H/name;c.download('/content/weak8/'+name,str(p))
            with tarfile.open(p) as t:t.extractall(H,filter='data')
            r=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest());(H/(name+'.receipt.json')).write_text(json.dumps(r,indent=2)+'\n')
            done.add(name);print('EXPANDED_RECOVERED',name,r,flush=True)
    except Exception as e:print('EXPANDED_RECOVERY_RETRY',type(e).__name__,flush=True)
    if len(done)<len(names):time.sleep(35)
print('EXPANDED_COLLECTION_FINISHED',len(done),flush=True)
