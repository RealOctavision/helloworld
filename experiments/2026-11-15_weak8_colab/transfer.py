"""Small explicit transfers through the installed official Colab CLI client."""
from pathlib import Path
import argparse,hashlib,json
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('mode',choices=['upload','download']);p.add_argument('names',nargs='+');a=p.parse_args()
state.auth_provider=AuthProvider.OAUTH2;c=ContentsClient(state.get_session('capstone-weak8-20261115'))
for name in a.names:
    assert Path(name).name==name
    local=H/name;remote='/content/weak8/'+name
    try:
        if a.mode=='upload':c.upload(str(local),remote)
        else:c.download(remote,str(local))
    except Exception as e:
        # The client exception embeds a signed runtime URL. Do not log it.
        print('TRANSFER_FAILED',a.mode,name,type(e).__name__,flush=True)
        raise SystemExit(1) from None
    receipt=dict(bytes=local.stat().st_size,sha256=hashlib.file_digest(local.open('rb'),'sha256').hexdigest())
    (H/(name+'.transfer.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(a.mode,name,receipt,flush=True)
