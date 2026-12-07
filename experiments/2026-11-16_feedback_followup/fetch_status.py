from pathlib import Path
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
c=ContentsClient(state.get_session('capstone-feedback-20261116'));h=Path(__file__).resolve().parent
for name in ['acquire.log','prepare.log','campaign.log','temporal.log']:
 try:
  c.download('/content/review53/'+name,str(h/name));print(name,(h/name).read_text(errors='replace')[-1400:])
 except FileNotFoundError:print(name,'not present')
