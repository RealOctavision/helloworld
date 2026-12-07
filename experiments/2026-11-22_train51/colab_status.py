"""Read only this experiment's progress and metrics from its allocated runtime."""
from pathlib import Path
import re
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
client=ContentsClient(session)
root=Path(__file__).resolve().parent
for file in ('progress.log','evaluation.log'):
    temp=root/('colab_'+file+'.partial')
    try:
        client.download('/content/merged51/experiment/'+file,str(temp))
        clean=re.sub(r'https?://\S+','[URL]',temp.read_text(errors='replace'))
        (root/('colab_'+file)).write_text(clean)
        print('\n'.join(clean.splitlines()[-7:]),flush=True)
        temp.unlink()
    except FileNotFoundError:pass
    except Exception as exc:print(file,type(exc).__name__,flush=True)
