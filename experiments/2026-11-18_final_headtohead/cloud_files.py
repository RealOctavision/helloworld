"""Copy named experiment artifacts with capped retries, no signed URL logging."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,time,requests
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
SESSION="capstone-h2h-1118"
H=Path(__file__).resolve().parent
req=requests.request
def bounded(*args,**kwargs):
    kwargs.setdefault("timeout",(20,120))
    return req(*args,**kwargs)
requests.request=bounded
def copy_file(arg):
    client=ContentsClient(state.get_session(SESSION))
    p=Path(arg); remote="/content/"+p.name
    for attempt in range(5):
        try:
            if sys.argv[1]=="up":client.upload(str(p),remote)
            elif sys.argv[1]=="get":
                p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
                client.download(remote,str(tmp));tmp.replace(p)
            else:raise ValueError(sys.argv[1])
            print(sys.argv[1],p.name,p.stat().st_size,flush=True);return
        except requests.RequestException:
            if attempt==4:raise RuntimeError("Transfer failed: "+p.name) from None
            time.sleep(attempt+1)
if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:list(pool.map(copy_file,sys.argv[2:]))
