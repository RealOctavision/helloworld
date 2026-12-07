from pathlib import Path
import requests
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
h=Path(__file__).resolve().parent;c=ContentsClient(state.get_session('capstone-revision-20261118'))
request=requests.request
def bounded(*a,**kw):kw.setdefault('timeout',(15,60));return request(*a,**kw)
requests.request=bounded
changed=0
for name in ['fresh_prepare.log','repeats.log','capacity.log','fresh_evaluate.log','capacity_fresh.log','matched_analysis.log','temporal_operations.log','packing.log']:
 try:
  p=h/('remote_'+name);before=p.read_bytes() if p.exists() else None
  c.download('/content/revision53/'+name,str(p));after=p.read_bytes()
  if before!=after:
   changed+=1;s=after.decode(errors='replace');tail=s[-1400:] if 'Traceback' in s else '\n'.join(s.splitlines()[-4:]);print(name,tail,flush=True)
 except FileNotFoundError:print(name,'not started')
 except requests.RequestException:print(name,'connection failed; retry later',flush=True)
print('CHANGED_LOGS',changed,flush=True)
