"""Recover completed evaluation phases; never touch data/model selection."""
from pathlib import Path
import json,hashlib,tarfile,time,argparse
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent;state.auth_provider=AuthProvider.OAUTH2
names=['frozen_outputs.tar.gz','confirmation_outputs.tar.gz','legacy_confirmation_outputs.tar.gz','natural_confirmation_outputs.tar.gz','reference_outputs.tar.gz','final_model_files.tar.gz']
p=argparse.ArgumentParser();p.add_argument('--names',nargs='+');args=p.parse_args()
if args.names:names=args.names
done=set();start=time.monotonic()
for name in names:
    p=H/name;r=H/(name+'.receipt.json')
    if p.exists() and r.exists() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==json.loads(r.read_text())['sha256']:done.add(name)
while len(done)<len(names) and time.monotonic()-start<21600:
    try:
        c=ContentsClient(state.get_session('capstone-weak8-20261115'));available={v['name'] for v in c.list_dir('/content/weak8')['content']}
        for name in names:
            if name in done or name not in available:continue
            p=H/name
            if name+'.parts.json' in available:
                spec=H/(name+'.parts.json');c.download('/content/weak8/'+spec.name,str(spec));manifest=json.loads(spec.read_text())
                with p.open('wb') as out:
                    for part in manifest['parts']:
                        dest=H/part['name']
                        if not dest.exists() or hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()!=part['sha256']:c.download('/content/weak8/'+part['name'],str(dest))
                        assert hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()==part['sha256'];out.write(dest.read_bytes())
                assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==manifest['sha256']
            else:c.download('/content/weak8/'+name,str(p))
            with tarfile.open(p) as t:t.extractall(H,filter='data')
            r=dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest());(H/(name+'.receipt.json')).write_text(json.dumps(r,indent=2)+'\n')
            done.add(name);print('FINAL_RECOVERED',name,r,flush=True)
    except Exception as e:print('FINAL_RECOVERY_RETRY',type(e).__name__,flush=True)
    if len(done)<len(names):time.sleep(35)
print('FINAL_COLLECTION_FINISHED',len(done),flush=True)
