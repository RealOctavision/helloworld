from pathlib import Path
import sys,requests
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
H=Path(__file__).resolve().parent;c=ContentsClient(state.get_session('capstone-revision-20261118'));request=requests.request
def bounded(*a,**kw):kw.setdefault('timeout',(15,90));return request(*a,**kw)
requests.request=bounded
for name in sys.argv[1:]:
    assert '..' not in Path(name).parts and not Path(name).is_absolute()
    p=H/'remote'/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.download')
    try:
        c.download('/content/revision53/'+name,str(tmp));tmp.replace(p);print('FETCHED',name,p.stat().st_size,flush=True)
    except FileNotFoundError:print('NOT_READY',name,flush=True)
    except requests.RequestException:print('CONNECTION_FAILED',name,flush=True)
